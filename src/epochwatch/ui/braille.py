"""Line charts on braille cells: each character is a grid of 2 x 4 dots."""

DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))  # [row][column]


def scale(value, lo, hi, size):
    """Map lo..hi to the integers 0..size-1 (clamped); a flat range maps to the middle."""
    if size <= 1:
        return 0
    if hi <= lo:
        return (size - 1) // 2
    return max(0, min(size - 1, int((value - lo) / (hi - lo) * (size - 1) + 0.5)))


def line(x0, y0, x1, y1):
    """Bresenham: every dot from one point to the other, both included."""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = 1 if x0 < x1 else -1, 1 if y0 < y1 else -1
    error = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x0 += sx
        if twice <= dx:
            error += dx
            y0 += sy


class Canvas:
    """width x height characters; dot (0, 0) is the top left corner."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.bits = [[0] * width for _ in range(height)]
        self.owner = [[None] * width for _ in range(height)]

    def dot(self, x, y, owner):
        col, row = x // 2, y // 4
        if 0 <= col < self.width and 0 <= row < self.height:
            self.bits[row][col] |= DOTS[y % 4][x % 2]
            self.owner[row][col] = owner  # drawn last wins

    def path(self, points, owner):
        if len(points) == 1:
            self.dot(*points[0], owner)
        for a, b in zip(points, points[1:]):
            for x, y in line(*a, *b):
                self.dot(x, y, owner)

    def cells(self):
        """Rows of [character, owner]."""
        return [[[chr(0x2800 + b) if b else " ", o] for b, o in zip(bits, owners)]
                for bits, owners in zip(self.bits, self.owner)]
