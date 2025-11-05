import sys


tp = 4
is_read = False

if len(sys.argv) == 2:
    block_id = int(sys.argv[1])
    is_read = True
    tp = 1

def write_shorts_to_file(filename, offset_values):
    with open(filename, 'r+b') as f:
        for offset, value in offset_values:
            data = value.to_bytes(2, byteorder='little', signed=True)
            f.seek(offset)
            f.write(data)
            print(f"offset {offset}: {value} (0x{value:04x})")

            f.seek(offset)
            read_data = f.read(2)
            read_value = int.from_bytes(read_data, byteorder='little', signed=True)

            if read_value != value:
                raise ValueError("")
            
def read_shorts_from_file(filename, offset_values):
    with open(filename, 'r+b') as f:
        for offset, value in offset_values:
            f.seek(offset)
            read_data = f.read(2)
            read_value = int.from_bytes(read_data, byteorder='little', signed=True)

            print(f"offset {offset}: {read_value} (0x{read_value:04x})")

l = 62
b = 128
k_offset = 0
k_pe_offset = 512 * 2 * b * l // tp
indexer_offset = (512 + 64) * 2 * b * l // tp

layer_size = [512 * 2 * 128, 64 * 2 * 128, 128 * 2 * 128]
block_size = sum(layer_size) * l

block_offset = 123 * block_size

if not is_read:
    offsets_values = [
        (block_offset + k_offset, 1),
        (block_offset + k_pe_offset, 20),
        (block_offset + indexer_offset, 30),
    ]
    write_shorts_to_file('/dev/shm/p0', offsets_values)

    offsets_values = [
        (block_offset + k_offset, 2),
        (block_offset + k_pe_offset, 21),
        (block_offset + indexer_offset, 31),
    ]
    write_shorts_to_file('/dev/shm/p1', offsets_values)

    offsets_values = [
        (block_offset + k_offset, 3),
        (block_offset + k_pe_offset, 22),
        (block_offset + indexer_offset, 32),
    ]
    write_shorts_to_file('/dev/shm/p2', offsets_values)

    offsets_values = [
        (block_offset + k_offset, 4),
        (block_offset + k_pe_offset, 23),
        (block_offset + indexer_offset, 33),
    ]
    write_shorts_to_file('/dev/shm/p3', offsets_values)

else:
    block_offset = block_id * block_size

    offsets_values = [
        (block_offset + k_offset, 1),
        (block_offset + k_offset + layer_size[0] // 4, 2),
        (block_offset + k_offset + layer_size[0] * 2 // 4, 3),
        (block_offset + k_offset + layer_size[0] * 3 // 4, 4),

        (block_offset + k_pe_offset, 20),
        (block_offset + k_pe_offset + layer_size[1] // 4, 21),
        (block_offset + k_pe_offset + layer_size[1] * 2 // 4, 22),
        (block_offset + k_pe_offset + layer_size[1] * 3 // 4, 23),

        (block_offset + indexer_offset, 30),
        (block_offset + indexer_offset + layer_size[2] // 4, 31),
        (block_offset + indexer_offset + layer_size[2] * 2 // 4, 32),
        (block_offset + indexer_offset + layer_size[2] * 3 // 4, 33),
    ]

    read_shorts_from_file('/dev/shm/p', offsets_values)