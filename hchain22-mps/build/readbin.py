import struct, numpy as np
def read(path):
    b = open(path, 'rb').read(); n = struct.unpack_from('<2i', b)[1]; o = 8; T = []
    for i in range(n):
        nb, = struct.unpack_from('<i', b, o); o += 4; D = {}
        for _ in range(nb):
            s, nl, zl, r, c = struct.unpack_from('<5i', b, o); o += 20; D[s, nl, zl] = np.frombuffer(b, '<f8', r*c, o).reshape(r, c); o += 8*r*c
        T.append(D)
    return T
