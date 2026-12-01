use std::sync::{mpsc, Arc, Mutex};

use nalgebra::DMatrix;

// Must match the workgroup dimensions in wgpu_matmul.wgsl.
const TILE: u32 = 16;

#[derive(Debug)]
pub(super) struct WgpuBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    name: String,
    failure: Arc<Mutex<Option<String>>>,
}

impl WgpuBackend {
    pub(super) fn new() -> Result<Self, String> {
        let backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .enumerate_adapters(backends)
            .into_iter()
            .filter_map(|adapter| {
                let rank = match adapter.get_info().device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    _ => return None,
                };
                Some((rank, adapter))
            })
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, adapter)| adapter)
            .ok_or("No hardware Metal or Vulkan adapter available for wgpu training")?;
        let info = adapter.get_info();
        let name = format!("wgpu: {} ({:?})", info.name, info.backend);
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("chain TDNN training"),
            required_limits: adapter.limits(),
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&descriptor, None))
            .map_err(|e| format!("Failed to open {name}: {e}"))?;
        let failure = Arc::new(Mutex::new(None));
        let uncaptured = Arc::clone(&failure);
        device.on_uncaptured_error(Box::new(move |e| {
            uncaptured
                .lock()
                .unwrap()
                .get_or_insert_with(|| e.to_string());
        }));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |reason, message| {
            lost.lock()
                .unwrap()
                .get_or_insert_with(|| format!("device lost ({reason:?}): {message}"));
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chain TDNN matrix multiply"),
            source: wgpu::ShaderSource::Wgsl(include_str!("wgpu_matmul.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("chain TDNN matrix multiply"),
            layout: None,
            module: &shader,
            entry_point: Some("multiply"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(e) = failure.lock().unwrap().as_ref() {
            return Err(format!(
                "Failed to initialize matrix multiply on {name}: {e}"
            ));
        }
        let layout = pipeline.get_bind_group_layout(0);
        Ok(Self {
            device,
            queue,
            pipeline,
            layout,
            name,
            failure,
        })
    }

    pub(super) fn name(&self) -> String {
        self.name.clone()
    }

    fn check_device(&self) -> Result<(), String> {
        match self.failure.lock().unwrap().as_ref() {
            Some(e) => Err(format!("{}: {e}", self.name)),
            None => Ok(()),
        }
    }

    fn upload(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, String> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: contents.len() as u64,
            usage,
            mapped_at_creation: true,
        });
        self.check_device()?;
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(contents);
        buffer.unmap();
        Ok(buffer)
    }

    fn input(&self, label: &str, matrix: &DMatrix<f64>) -> Result<wgpu::Buffer, String> {
        let values: Vec<f32> = matrix.as_slice().iter().map(|&x| x as f32).collect();
        self.upload(
            label,
            bytemuck::cast_slice(&values),
            wgpu::BufferUsages::STORAGE,
        )
    }

    pub(super) fn product(
        &self,
        a: &DMatrix<f64>,
        transpose_a: bool,
        b: &DMatrix<f64>,
        transpose_b: bool,
    ) -> Result<DMatrix<f64>, String> {
        self.check_device()?;
        let (rows, inner) = if transpose_a {
            (a.ncols(), a.nrows())
        } else {
            a.shape()
        };
        let (b_inner, cols) = if transpose_b {
            (b.ncols(), b.nrows())
        } else {
            b.shape()
        };
        if b_inner != inner {
            return Err(format!("Incompatible matrix shapes for wgpu product ({rows}x{inner} times {b_inner}x{cols})"));
        }
        let limits = self.device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let storage_bytes = |m: usize, n: usize| {
            (m as u64)
                .checked_mul(n as u64)
                .and_then(|len| len.checked_mul(4))
                .filter(|&bytes| bytes <= max_bytes)
                .ok_or_else(|| {
                    format!(
                        "Matrix {m}x{n} exceeds the {max_bytes}-byte storage buffer limit on {}",
                        self.name
                    )
                })
        };
        let output_bytes = storage_bytes(rows, cols)?;
        if rows == 0 || cols == 0 || inner == 0 {
            return Ok(DMatrix::zeros(rows, cols));
        }
        storage_bytes(rows, inner)?;
        storage_bytes(inner, cols)?;
        // Nonempty float32 matrices fitting a storage binding have u32 indices.
        let rows32 = rows as u32;
        let cols32 = cols as u32;
        let groups_x = rows32.div_ceil(TILE);
        let groups_y = cols32.div_ceil(TILE);
        if groups_x.max(groups_y) > limits.max_compute_workgroups_per_dimension {
            return Err(format!(
                "Matrix {rows}x{cols} exceeds the dispatch limit on {}",
                self.name
            ));
        }
        let a = self.input("left matrix", a)?;
        let b = self.input("right matrix", b)?;
        let shape = [
            rows32,
            cols32,
            inner as u32,
            transpose_a as u32,
            transpose_b as u32,
        ];
        let params = self.upload(
            "product dimensions",
            bytemuck::cast_slice(&shape),
            wgpu::BufferUsages::UNIFORM,
        )?;
        let result = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("product"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("product readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.check_device()?;
        let buffers = [&a, &b, &result, &params];
        let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("product bindings"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        self.check_device()?;
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        self.device.poll(wgpu::Maintain::Wait);
        self.check_device()?;
        rx.recv()
            .map_err(|e| format!("wgpu readback callback failed: {e}"))?
            .map_err(|e| format!("wgpu buffer mapping failed: {e}"))?;
        let mapped = slice.get_mapped_range();
        let output = DMatrix::from_iterator(
            rows,
            cols,
            bytemuck::cast_slice::<_, f32>(&mapped)
                .iter()
                .map(|&x| f64::from(x)),
        );
        drop(mapped);
        readback.unmap();
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a physical Metal or Vulkan GPU"]
    fn rectangular_products_on_hardware() {
        let gpu = WgpuBackend::new().unwrap();
        eprintln!("Testing matrix products on {}", gpu.name());
        // Partial tiles in all three dimensions detect indexing and padding errors.
        let a = DMatrix::from_fn(19, 29, |i, k| ((3 * i + k) as f64).sin());
        let b = DMatrix::from_fn(29, 17, |k, j| ((k + 2 * j) as f64).cos());
        let expected = &a * &b;
        for ta in [false, true] {
            for tb in [false, true] {
                let left = if ta { a.transpose() } else { a.clone() };
                let right = if tb { b.transpose() } else { b.clone() };
                let actual = gpu.product(&left, ta, &right, tb).unwrap();
                assert_eq!(actual.shape(), expected.shape());
                let error = (actual - &expected).amax();
                assert!(error < 1e-5, "transpose={ta},{tb}: max error {error}");
            }
        }
        assert!(gpu.product(&a, false, &a, false).is_err());
        assert_eq!(
            gpu.product(&DMatrix::zeros(5, 0), false, &DMatrix::zeros(0, 3), false)
                .unwrap(),
            DMatrix::zeros(5, 3)
        );
    }
}
