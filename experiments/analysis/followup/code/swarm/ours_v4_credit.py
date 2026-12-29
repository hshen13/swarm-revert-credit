
def reader_writes(row):
    for wave in row["waves"]:
        for write in wave["readers"]:
            yield wave, write
