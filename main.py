import sys
from PySide6 import QtWidgets
from app.main_window import TrajectoryApp

def main():
    app = QtWidgets.QApplication(sys.argv)
    win = TrajectoryApp()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
