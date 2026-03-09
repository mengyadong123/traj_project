import pyqtgraph as pg

class FoldedAxisItem(pg.AxisItem):
    """自定义X坐标轴，处理展开折返时的文本显示。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_ratio = 1.0

    def set_max_ratio(self, r):
        self.max_ratio = r
        self.picture = None
        self.update()

    def tickStrings(self, values, scale, spacing):
        strings = []
        for v in values:
            if self.max_ratio <= 1.0:
                val = v
            else:
                if v <= self.max_ratio:
                    val = v
                else:
                    val = 2.0 * self.max_ratio - v
            strings.append(f"{val:.2f}")
        return strings
