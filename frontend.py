import sys
import os
import subprocess

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QFileDialog,
    QVBoxLayout, QLineEdit, QStackedWidget, QMessageBox
)
from PyQt6.QtCore import Qt, QPropertyAnimation, QRect
from PyQt6.QtGui import QPainter, QPixmap

import matplotlib.pyplot as plt

try:
    import skrf as rf
except Exception:
    rf = None  # We'll show a friendly error if user clicks plot without skrf


BG_FILENAME = "futuristic-circuit-board-background-with-digital-hud-elements-on-black-modern-photo.jpg"


def plot_sparams_db(s2p_path: str, title: str = ""):
    """Plot S11 and S21 magnitudes in dB vs frequency."""
    if rf is None:
        raise RuntimeError("scikit-rf is not installed. Run: pip install scikit-rf")

    ntw = rf.Network(s2p_path)
    freqs = ntw.frequency.f  # Hz

    s11 = ntw.s[:, 0, 0]
    s21 = ntw.s[:, 1, 0]

    s11_db = 20 * np.log10(np.maximum(np.abs(s11), 1e-15))
    s21_db = 20 * np.log10(np.maximum(np.abs(s21), 1e-15))

    plt.figure(figsize=(9, 5))
    plt.plot(freqs, s11_db, label="S11 (dB)")
    plt.plot(freqs, s21_db, label="S21 (dB)")
    plt.title(title or os.path.basename(s2p_path))
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


class WizardGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PAD Extraction Wizard")
        self.resize(900, 550)

        # ---------- Background (cover) ----------
        self.bg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), BG_FILENAME)
        self.bg_pixmap = QPixmap(self.bg_path) if os.path.exists(self.bg_path) else None

        # Data
        self.file_L = None
        self.file_2L = None
        self.output_dir = None

        # Outputs after run
        self.out_left_pad = None
        self.out_right_pad = None
        self.out_isolated = None

        # ---------- Stacked pages ----------
        self.stack = QStackedWidget(self)
        self.stack.setStyleSheet("background: transparent;")  # IMPORTANT

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.stack)

        self.pages = []
        self._build_pages()
        self.stack.setCurrentIndex(0)

    # ---------- Background paint ----------
    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)

        if not self.bg_pixmap or self.bg_pixmap.isNull():
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            return

        scaled = self.bg_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation
        )

        x = (scaled.width() - self.width()) // 2
        y = (scaled.height() - self.height()) // 2
        painter.drawPixmap(-x, -y, scaled)

    # ---------- UI helpers ----------
    def _build_pages(self):
        self.pages.append(self._welcome_page())
        self.pages.append(self._file_page("Select L file (.s2p)", self.set_L))
        self.pages.append(self._file_page("Select 2L file (.s2p)", self.set_2L))
        self.pages.append(self._param_page())
        self.pages.append(self._output_page())
        self.pages.append(self._run_and_plot_page())

        for p in self.pages:
            self.stack.addWidget(p)

    def _base_card(self, title: str):
        card = QWidget()
        card.setFixedSize(620, 400)

        card.setStyleSheet("""
            QWidget {
                background-color: rgba(0, 0, 0, 155);
                border-radius: 18px;
            }
            QLabel { color: white; }
            QLineEdit {
                padding: 10px;
                border-radius: 10px;
                background: rgba(255,255,255,235);
                color: black;
            }
            QPushButton {
                padding: 10px 14px;
                border-radius: 12px;
                background-color: rgba(30, 144, 255, 230);
                color: white;
                font-weight: 650;
            }
            QPushButton:hover { background-color: rgba(99, 179, 255, 240); }
            QPushButton:disabled { background-color: rgba(120,120,120,160); color: rgba(255,255,255,180); }
        """)

        layout = QVBoxLayout(card)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_lbl = QLabel(title)
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet("font-size: 22px; font-weight: 800;")
        layout.addWidget(title_lbl)
        layout.addSpacing(16)
        return card, layout

    def _wrap_center(self, card: QWidget) -> QWidget:
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(card, alignment=Qt.AlignmentFlag.AlignCenter)
        return container

    # ---------- Pages ----------
    def _welcome_page(self):
        card, layout = self._base_card("Welcome to PAD Extraction")

        if not os.path.exists(self.bg_path):
            warn = QLabel(
                f"⚠ Background image not found:\n{BG_FILENAME}\n\n"
                "Put it in the same folder as frontend.py"
            )
            warn.setAlignment(Qt.AlignmentFlag.AlignCenter)
            warn.setStyleSheet("color: #ffcc66;")
            layout.addWidget(warn)

        sub = QLabel("This wizard will guide you through\nline isolation and pad extraction.\n\nYou can plot S11/S21 in dB after running.")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("font-size: 14px;")
        layout.addWidget(sub)

        layout.addSpacing(18)

        btn = QPushButton("Start")
        btn.clicked.connect(self.next_page)
        layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)

        return self._wrap_center(card)

    def _file_page(self, title: str, setter):
        card, layout = self._base_card(title)

        label = QLabel("No file selected")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("font-size: 13px;")
        layout.addWidget(label)
        layout.addSpacing(10)

        next_btn = QPushButton("Next")
        next_btn.setEnabled(False)

        def choose():
            f, _ = QFileDialog.getOpenFileName(self, title, "", "S2P Files (*.s2p *.S2P)")
            if f:
                setter(f)
                label.setText(os.path.basename(f))
                next_btn.setEnabled(True)

        pick_btn = QPushButton("Select File")
        pick_btn.clicked.connect(choose)

        layout.addWidget(pick_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addSpacing(10)

        next_btn.clicked.connect(self.next_page)
        layout.addWidget(next_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        return self._wrap_center(card)

    def _param_page(self):
        card, layout = self._base_card("Enter parameters")

        self.year_input = QLineEdit()
        self.year_input.setPlaceholderText("Year (e.g. 2015)")
        self.length_input = QLineEdit()
        self.length_input.setPlaceholderText("Length L (e.g. 300)")

        layout.addWidget(self.year_input)
        layout.addWidget(self.length_input)
        layout.addSpacing(10)

        next_btn = QPushButton("Next")
        next_btn.setEnabled(False)

        def validate():
            try:
                int(self.year_input.text())
                int(self.length_input.text())
                next_btn.setEnabled(True)
            except ValueError:
                next_btn.setEnabled(False)

        self.year_input.textChanged.connect(validate)
        self.length_input.textChanged.connect(validate)

        next_btn.clicked.connect(self.next_page)
        layout.addWidget(next_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        return self._wrap_center(card)

    def _output_page(self):
        card, layout = self._base_card("Select output directory")

        self.out_label = QLabel("No directory selected")
        self.out_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.out_label.setStyleSheet("font-size: 13px;")
        layout.addWidget(self.out_label)
        layout.addSpacing(10)

        next_btn = QPushButton("Next")
        next_btn.setEnabled(False)

        def choose():
            d = QFileDialog.getExistingDirectory(self, "Select Output Folder")
            if d:
                self.output_dir = d
                self.out_label.setText(d)
                next_btn.setEnabled(True)

        pick_btn = QPushButton("Choose Folder")
        pick_btn.clicked.connect(choose)

        layout.addWidget(pick_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addSpacing(10)

        next_btn.clicked.connect(self.next_page)
        layout.addWidget(next_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        return self._wrap_center(card)

    def _run_and_plot_page(self):
        card, layout = self._base_card("Run + Plot")

        self.status = QLabel("Click Run to generate pads + isolated line.")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.status)

        layout.addSpacing(10)

        run_btn = QPushButton("Run Pad Extraction + Line Isolation")
        run_btn.clicked.connect(self.run_backend)
        layout.addWidget(run_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addSpacing(16)

        # Plot buttons
        self.btn_plot_L = QPushButton("Plot L (S11/S21 dB)")
        self.btn_plot_2L = QPushButton("Plot 2L (S11/S21 dB)")
        self.btn_plot_iso = QPushButton("Plot Isolated Line (S11/S21 dB)")
        self.btn_plot_left = QPushButton("Plot Left Pad (S11/S21 dB)")
        self.btn_plot_right = QPushButton("Plot Right Pad (S11/S21 dB)")

        # Disable outputs until run completes
        self.btn_plot_iso.setEnabled(False)
        self.btn_plot_left.setEnabled(False)
        self.btn_plot_right.setEnabled(False)

        self.btn_plot_L.clicked.connect(lambda: self.plot_file(self.file_L, "Original L"))
        self.btn_plot_2L.clicked.connect(lambda: self.plot_file(self.file_2L, "Original 2L"))
        self.btn_plot_iso.clicked.connect(lambda: self.plot_file(self.out_isolated, "Isolated Line"))
        self.btn_plot_left.clicked.connect(lambda: self.plot_file(self.out_left_pad, "Left Pad"))
        self.btn_plot_right.clicked.connect(lambda: self.plot_file(self.out_right_pad, "Right Pad"))

        layout.addWidget(self.btn_plot_L, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.btn_plot_2L, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.btn_plot_iso, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.btn_plot_left, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.btn_plot_right, alignment=Qt.AlignmentFlag.AlignCenter)

        return self._wrap_center(card)

    # ---------- Navigation ----------
    def next_page(self):
        idx = self.stack.currentIndex()
        if idx < self.stack.count() - 1:
            self.animate_transition(idx + 1)

    def animate_transition(self, next_idx):
        geo = self.stack.geometry()
        nextw = self.stack.widget(next_idx)

        nextw.setGeometry(geo.width(), 0, geo.width(), geo.height())
        self.stack.setCurrentWidget(nextw)

        anim = QPropertyAnimation(nextw, b"geometry")
        anim.setDuration(380)
        anim.setStartValue(QRect(geo.width(), 0, geo.width(), geo.height()))
        anim.setEndValue(QRect(0, 0, geo.width(), geo.height()))
        anim.start()
        self.anim = anim

    # ---------- Setters ----------
    def set_L(self, f): self.file_L = f
    def set_2L(self, f): self.file_2L = f

    # ---------- Run backend ----------
    def run_backend(self):
        if not self.file_L or not self.file_2L:
            QMessageBox.warning(self, "Missing", "Please select both S2P files.")
            return
        if not self.output_dir:
            QMessageBox.warning(self, "Missing", "Please select an output directory.")
            return

        try:
            year = int(self.year_input.text())
            length = int(self.length_input.text())
        except ValueError:
            QMessageBox.warning(self, "Error", "Year and Length must be integers.")
            return

        result = subprocess.run(
            [sys.executable, "pads.py", self.file_L, self.file_2L, str(year), str(length), self.output_dir],
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            QMessageBox.critical(self, "Error", result.stderr)
            return

        lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
        if len(lines) < 3:
            QMessageBox.critical(self, "Error", "Backend did not return 3 output filenames.")
            return

        left_name, right_name, iso_name = lines[0], lines[1], lines[2]
        self.out_left_pad = os.path.join(self.output_dir, left_name)
        self.out_right_pad = os.path.join(self.output_dir, right_name)
        self.out_isolated = os.path.join(self.output_dir, iso_name)

        self.status.setText(
            "✅ Done!\n\nOutputs:\n"
            f"- {left_name}\n- {right_name}\n- {iso_name}\n\nYou can plot outputs now."
        )

        self.btn_plot_iso.setEnabled(True)
        self.btn_plot_left.setEnabled(True)
        self.btn_plot_right.setEnabled(True)

        QMessageBox.information(self, "Success", "Extraction completed.\n\n" + result.stdout.strip())

    # ---------- Plot ----------
    def plot_file(self, path: str, title: str):
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Missing", "That file does not exist yet.")
            return
        try:
            plot_sparams_db(path, title=title)
        except Exception as e:
            QMessageBox.critical(self, "Plot Error", str(e))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = WizardGUI()
    gui.show()
    sys.exit(app.exec())
    
