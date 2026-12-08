def permutation(size, generator):
    indices = list(range(size))
    generator.shuffle(indices)
    return tuple(indices)
