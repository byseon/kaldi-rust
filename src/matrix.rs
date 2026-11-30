use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const HEADER_SIZE: u64 = 15; // Binary marker, matrix token, two size-prefixed int32s.

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_dimension(input: &mut impl Read) -> io::Result<usize> {
    if read_bytes::<1>(input)? != [4] {
        return Err(invalid("expected a Kaldi int32 dimension marker"));
    }
    let value = i32::from_le_bytes(read_bytes(input)?);
    usize::try_from(value).map_err(|_| invalid("negative matrix dimension"))
}

pub fn read(path: &Path) -> io::Result<Vec<Vec<f64>>> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut input = BufReader::new(file);
    if read_bytes::<2>(&mut input)? != *b"\0B" {
        return Err(invalid("expected a standalone Kaldi binary object"));
    }
    let width = match &read_bytes::<3>(&mut input)? {
        b"FM " => 4,
        b"DM " => 8,
        _ => return Err(invalid("expected an uncompressed FM or DM matrix")),
    };
    let rows = read_dimension(&mut input)?;
    let cols = read_dimension(&mut input)?;
    if (rows == 0) != (cols == 0) {
        return Err(invalid("empty matrices must have shape 0 by 0"));
    }
    let payload_size = (rows as u64 * cols as u64).checked_mul(width);
    if payload_size.is_none() || payload_size != length.checked_sub(HEADER_SIZE) {
        return Err(invalid("file length does not match matrix dimensions"));
    }

    let mut result = Vec::new();
    for _ in 0..rows {
        let mut row = Vec::new();
        row.try_reserve_exact(cols).map_err(io::Error::other)?;
        for _ in 0..cols {
            let value = if width == 4 {
                f64::from(f32::from_le_bytes(read_bytes(&mut input)?))
            } else {
                f64::from_le_bytes(read_bytes(&mut input)?)
            };
            row.push(value);
        }
        result.push(row);
    }
    Ok(result)
}

pub fn write(path: &Path, rows: &[Vec<f64>], double_precision: bool) -> io::Result<()> {
    let cols = rows.first().map_or(0, Vec::len);
    if !rows.is_empty() && cols == 0 {
        return Err(invalid("empty matrices must have shape 0 by 0"));
    }
    if rows.iter().any(|row| row.len() != cols) {
        return Err(invalid("matrix rows have different lengths"));
    }
    let row_count = i32::try_from(rows.len()).map_err(|_| invalid("too many matrix rows"))?;
    let col_count = i32::try_from(cols).map_err(|_| invalid("too many matrix columns"))?;

    // Keep symlinks to existing files intact when atomically replacing their target.
    let destination = if path.is_symlink() {
        fs::canonicalize(path)?
    } else {
        path.to_owned()
    };
    let permissions = match fs::metadata(&destination) {
        Ok(metadata) if metadata.is_file() => Some(metadata.permissions()),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular output file",
            ))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    let directory = destination.parent().unwrap_or(Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    let mut output = BufWriter::new(temporary.as_file());
    output.write_all(if double_precision {
        b"\0BDM "
    } else {
        b"\0BFM "
    })?;
    for dimension in [row_count, col_count] {
        output.write_all(&[4])?;
        output.write_all(&dimension.to_le_bytes())?;
    }
    for row in rows {
        for &value in row {
            if double_precision {
                output.write_all(&value.to_le_bytes())?;
            } else {
                output.write_all(&(value as f32).to_le_bytes())?;
            }
        }
    }
    output.flush()?;
    drop(output);
    if let Some(permissions) = permissions {
        temporary.as_file().set_permissions(permissions)?;
    }
    temporary.persist(destination)?;
    Ok(())
}
