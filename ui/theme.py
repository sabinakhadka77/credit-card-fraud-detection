"""
ui/theme.py

Shared look-and-feel constants and a Qt stylesheet (QSS) applied once at
the application level (Section 34: "clean banking-style desktop
interface... consistent typography... avoid excessive animations and
unnecessary decorative elements"). Every screen imports colors/spacing
from here instead of hand-rolling its own palette, so the app looks like
one coherent product rather than a collection of separately-styled forms.
"""

PRIMARY = "#1B3A6B"       # deep bank-navy — sidebar, headers, primary buttons
PRIMARY_DARK = "#122A50"
ACCENT = "#2E7D32"        # approvals / positive
DANGER = "#C62828"        # critical alerts
WARNING = "#B26A00"       # medium/high risk
BG = "#F4F6F9"
CARD_BG = "#FFFFFF"
BORDER = "#DCE1E8"
TEXT = "#1F2733"
TEXT_MUTED = "#6B7688"

RISK_COLORS = {
    "LOW": ACCENT,
    "MEDIUM": "#C9A227",
    "HIGH": WARNING,
    "CRITICAL": DANGER,
}

APP_STYLESHEET = f"""
QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {BG};
}}

#Sidebar {{
    background-color: {PRIMARY};
}}

#Sidebar QPushButton {{
    color: #E8EDF5;
    text-align: left;
    padding: 10px 18px;
    border: none;
    border-radius: 0px;
    font-size: 13px;
}}

#Sidebar QPushButton:hover {{
    background-color: {PRIMARY_DARK};
}}

#Sidebar QPushButton:checked {{
    background-color: {PRIMARY_DARK};
    font-weight: 600;
    border-left: 3px solid #E8EDF5;
}}

#SidebarTitle {{
    color: #FFFFFF;
    font-size: 16px;
    font-weight: 700;
    padding: 18px 16px 6px 16px;
}}

#SidebarSubtitle {{
    color: #9FB1CC;
    font-size: 11px;
    padding: 0 16px 14px 16px;
}}

#TopBar {{
    background-color: {CARD_BG};
    border-bottom: 1px solid {BORDER};
}}

QFrame#Card {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}

QLabel#KpiValue {{
    font-size: 24px;
    font-weight: 700;
    color: {PRIMARY};
}}

QLabel#KpiLabel {{
    font-size: 11px;
    color: {TEXT_MUTED};
    font-weight: 600;
    letter-spacing: 0.5px;
}}

QLabel#PageTitle {{
    font-size: 20px;
    font-weight: 700;
    color: {TEXT};
}}

QLabel#SectionTitle {{
    font-size: 14px;
    font-weight: 700;
    color: {TEXT};
    margin-top: 6px;
}}

QPushButton {{
    background-color: {PRIMARY};
    color: white;
    border: none;
    border-radius: 5px;
    padding: 7px 16px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {PRIMARY_DARK};
}}

QPushButton:disabled {{
    background-color: #A9B4C4;
}}

QPushButton#SecondaryButton {{
    background-color: {CARD_BG};
    color: {PRIMARY};
    border: 1px solid {PRIMARY};
}}

QPushButton#SecondaryButton:hover {{
    background-color: #EAF0FA;
}}

QPushButton#DangerButton {{
    background-color: {DANGER};
}}

QPushButton#DangerButton:hover {{
    background-color: #8E1F1F;
}}

QLineEdit, QComboBox, QDateEdit, QSpinBox, QDoubleSpinBox, QTextEdit {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 6px 8px;
}}

QTableWidget {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    gridline-color: {BORDER};
}}

QHeaderView::section {{
    background-color: #EEF1F6;
    color: {TEXT};
    padding: 6px;
    border: none;
    border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}

QTabWidget::pane {{
    border: 1px solid {BORDER};
    background-color: {CARD_BG};
}}

QTabBar::tab {{
    padding: 8px 16px;
}}

QTabBar::tab:selected {{
    font-weight: 700;
    color: {PRIMARY};
}}

QLabel#BadgeLOW {{ background-color: {ACCENT}; color: white; border-radius: 4px; padding: 2px 8px; }}
QLabel#BadgeMEDIUM {{ background-color: #C9A227; color: white; border-radius: 4px; padding: 2px 8px; }}
QLabel#BadgeHIGH {{ background-color: {WARNING}; color: white; border-radius: 4px; padding: 2px 8px; }}
QLabel#BadgeCRITICAL {{ background-color: {DANGER}; color: white; border-radius: 4px; padding: 2px 8px; }}
"""


def risk_badge_object_name(risk_level: str) -> str:
    return f"Badge{risk_level}" if risk_level in RISK_COLORS else ""
