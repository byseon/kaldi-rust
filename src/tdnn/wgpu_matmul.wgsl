// Indices use nalgebra's column-major layout. A workgroup computes a 16x16
// output tile, reading each 16x16 input tile once for all its dot products.
struct Shape {
    rows: u32,
    cols: u32,
    inner: u32,
    transpose_a: u32,
    transpose_b: u32,
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn multiply(@builtin(global_invocation_id) id: vec3<u32>,
            @builtin(local_invocation_id) lane: vec3<u32>) {
    let row = id.x;
    let col = id.y;
    var total = 0.0;
    for (var start = 0u; start < shape.inner; start += 16u) {
        let ka = start + lane.y;
        let kb = start + lane.x;
        var va = 0.0;
        var vb = 0.0;
        if row < shape.rows && ka < shape.inner {
            va = a[select(row + ka * shape.rows, ka + row * shape.inner,
                          shape.transpose_a != 0u)];
        }
        if kb < shape.inner && col < shape.cols {
            vb = b[select(kb + col * shape.inner, col + kb * shape.cols,
                          shape.transpose_b != 0u)];
        }
        tile_a[lane.y][lane.x] = va;
        tile_b[lane.y][lane.x] = vb;
        workgroupBarrier();
        for (var k = 0u; k < 16u; k += 1u) {
            total += tile_a[k][lane.x] * tile_b[lane.y][k];
        }
        workgroupBarrier();
    }
    if row < shape.rows && col < shape.cols {
        c[row + col * shape.rows] = total;
    }
}
