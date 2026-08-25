"""
GUI module for the Multi-User AI Face-Verified ATM Banking System.
Modern, company-grade dark-navy ATM interface built with Tkinter, ttk, and Pillow.
Supports multi-user account creation, user-isolated biometric enrollment,
and strictly enforces that money withdrawal is locked until the logged-in user's face is verified.
"""

import sys
import os
import cv2
import threading
import time
from datetime import datetime
from typing import Optional, Dict, Any, List
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import config
from src.authentication import (
    Session, 
    authenticate_credentials, 
    mask_account_number
)
from src.user_registration import register_user
from src.database import (
    get_user, 
    get_transactions, 
    update_user_balance, 
    get_all_transactions_df
)
from src.face_registration import (
    detect_faces, 
    save_user_face_profile, 
    load_user_face_profile
)
from src.face_verification import verify_live_face_frame
from src.transactions import (
    process_deposit, 
    process_withdrawal, 
    get_account_summary, 
    get_account_mini_statement
)
from src.reports import generate_receipt_text, export_transactions_to_csv
from src.analytics import create_analytics_figure

# High DPI awareness on Windows
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass


class ModernATMApp(tk.Tk):
    """Main Application Controller managing multi-user screens, state, and camera feeds."""

    def __init__(self):
        super().__init__()
        self.title(f"{config.APP_TITLE} - {config.BANK_NAME}")
        self.geometry("1180x800")
        self.minsize(1080, 740)
        self.configure(bg=config.THEME["bg_dark"])

        # Active camera capture state
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_camera_active = False
        self.camera_frame_raw = None
        self.camera_callback = None

        # Style configuration
        self._setup_styles()

        # Container for swappable screens
        self.container = tk.Frame(self, bg=config.THEME["bg_dark"])
        self.container.pack(side="top", fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        # Dictionary of active frames
        self.frames: Dict[str, tk.Frame] = {}

        # Show Login Screen on Launch
        self.show_screen("LoginFrame")

        # Window closing handler
        self.protocol("WM_DELETE_WINDOW", self.on_exit)

    def _setup_styles(self):
        """Configure ttk styles with dark navy and cyan theme."""
        style = ttk.Style()
        style.theme_use("clam")

        # Configure Treeview styling
        style.configure(
            "Treeview",
            background=config.THEME["bg_card"],
            foreground=config.THEME["text_primary"],
            fieldbackground=config.THEME["bg_card"],
            rowheight=32,
            font=config.FONTS["body"]
        )
        style.configure(
            "Treeview.Heading",
            background=config.THEME["bg_surface"],
            foreground=config.THEME["accent_cyan"],
            font=config.FONTS["body_bold"],
            relief="flat"
        )
        style.map(
            "Treeview",
            background=[("selected", config.THEME["accent_blue"])],
            foreground=[("selected", "#FFFFFF")]
        )

        style.configure(
            "Vertical.TScrollbar",
            background=config.THEME["bg_surface"],
            troughcolor=config.THEME["bg_dark"],
            arrowcolor=config.THEME["accent_cyan"]
        )

    def show_screen(self, frame_class_name: str, **kwargs):
        """Transition cleanly between views and manage camera teardown."""
        self.stop_camera()

        if frame_class_name in self.frames:
            self.frames[frame_class_name].destroy()

        frame_class = globals()[frame_class_name]
        frame = frame_class(parent=self.container, controller=self, **kwargs)
        self.frames[frame_class_name] = frame
        frame.grid(row=0, column=0, sticky="nsew")
        frame.tkraise()

    def start_camera(self, callback_fn):
        """Start background camera capture safely."""
        self.stop_camera()
        self.camera_callback = callback_fn
        self.is_camera_active = True

        try:
            self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform.startswith('win') else 0)
        except Exception as e:
            print(f"Error opening camera: {e}")
            self.is_camera_active = False
            return False

        if not self.cap or not self.cap.isOpened():
            self.is_camera_active = False
            return False

        self._camera_loop()
        return True

    def _camera_loop(self):
        """Periodic GUI timer loop for smooth camera rendering."""
        if not self.is_camera_active or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret and frame is not None:
            frame = cv2.flip(frame, 1)
            self.camera_frame_raw = frame.copy()
            if self.camera_callback:
                self.camera_callback(frame)

        if self.is_camera_active:
            self.after(25, self._camera_loop)

    def stop_camera(self):
        """Safely release webcam resources."""
        self.is_camera_active = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.camera_frame_raw = None
        self.camera_callback = None

    def on_exit(self):
        """Clean shutdown handler."""
        self.stop_camera()
        self.destroy()


# ==============================================================================
# HEADER COMPONENT
# ==============================================================================
class HeaderBar(tk.Frame):
    """Consistent top bar displaying bank branding, clock, and active user pill."""
    def __init__(self, parent, controller, show_user_pill=True):
        super().__init__(parent, bg=config.THEME["bg_card"], height=65, highlightthickness=1, highlightbackground=config.THEME["border"])
        self.pack(side="top", fill="x")
        self.controller = controller

        # Left branding
        left_box = tk.Frame(self, bg=config.THEME["bg_card"])
        left_box.pack(side="left", padx=20, pady=10)

        bank_lbl = tk.Label(
            left_box, 
            text=f"🏛️ {config.BANK_NAME}", 
            font=(config.FONT_FAMILY, 13, "bold"), 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        )
        bank_lbl.pack(anchor="w")

        sub_lbl = tk.Label(
            left_box, 
            text=config.APP_SUBTITLE, 
            font=(config.FONT_FAMILY, 9), 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        )
        sub_lbl.pack(anchor="w")

        # Right status area
        right_box = tk.Frame(self, bg=config.THEME["bg_card"])
        right_box.pack(side="right", padx=20, pady=10)

        self.clock_lbl = tk.Label(
            right_box, 
            text="", 
            font=(config.FONT_FAMILY, 9, "bold"), 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        )
        self.clock_lbl.pack(side="right", padx=10)
        self._update_clock()

        if show_user_pill and Session.is_logged_in():
            user = Session.get_user()
            name = user.get("full_name", user.get("name", "User"))
            user_text = f"👤 {name} ({mask_account_number(user['account_number'])})"
            user_lbl = tk.Label(
                right_box,
                text=user_text,
                font=config.FONTS["body_bold"],
                fg=config.THEME["text_primary"],
                bg=config.THEME["bg_surface"],
                padx=12,
                pady=4
            )
            user_lbl.pack(side="right", padx=10)

    def _update_clock(self):
        now_str = datetime.now().strftime("%d-%b-%Y  %I:%M:%S %p")
        self.clock_lbl.config(text=f"🕒 {now_str}")
        self.after(1000, self._update_clock)


# ==============================================================================
# 1. LOGIN SCREEN
# ==============================================================================
class LoginFrame(tk.Frame):
    """Multi-User ATM Authentication screen with Login, Register, Clear, and Keypad."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller
        self.active_entry = None

        HeaderBar(self, controller, show_user_pill=False)

        main_content = tk.Frame(self, bg=config.THEME["bg_dark"])
        main_content.pack(fill="both", expand=True, padx=40, pady=20)
        main_content.columnconfigure(0, weight=1)
        main_content.columnconfigure(1, weight=1)

        # Left Column: Welcome & Input Form Card
        left_card = tk.Frame(
            main_content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=35, 
            pady=25
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=15, pady=10)

        tk.Label(
            left_card, 
            text="MULTI-USER ATM LOGIN", 
            font=config.FONTS["title"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 4))

        tk.Label(
            left_card, 
            text="Enter your registered account number and 4-digit PIN.", 
            font=config.FONTS["body"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 15))

        # Demo Credentials Quick Helper Chip
        demo_box = tk.Frame(left_card, bg=config.THEME["bg_surface"], padx=12, pady=6)
        demo_box.pack(fill="x", pady=(0, 15))
        tk.Label(
            demo_box, 
            text=f"💡 Demo Acc: {config.DEMO_ACCOUNT_NUMBER} | PIN: {config.DEMO_PIN}",
            font=config.FONTS["small"],
            fg=config.THEME["accent_cyan"],
            bg=config.THEME["bg_surface"]
        ).pack(side="left")
        
        btn_autofill = tk.Button(
            demo_box,
            text="Autofill",
            font=config.FONTS["small"],
            bg=config.THEME["accent_blue"],
            fg="#FFFFFF",
            relief="flat",
            cursor="hand2",
            padx=8,
            pady=2,
            command=self.autofill_demo
        )
        btn_autofill.pack(side="right")

        # Account Number Field
        tk.Label(
            left_card, 
            text="ACCOUNT NUMBER", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(4, 2))

        self.acc_entry = tk.Entry(
            left_card, 
            font=(config.FONT_FAMILY, 13), 
            bg=config.THEME["bg_input"], 
            fg=config.THEME["text_primary"], 
            insertbackground=config.THEME["accent_cyan"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=config.THEME["border"],
            highlightcolor=config.THEME["accent_cyan"]
        )
        self.acc_entry.pack(fill="x", ipady=6, pady=(0, 12))
        self.acc_entry.bind("<FocusIn>", lambda e: self._set_active_entry(self.acc_entry))

        # PIN Field
        tk.Label(
            left_card, 
            text="4-DIGIT ATM PIN", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(4, 2))

        self.pin_entry = tk.Entry(
            left_card, 
            font=(config.FONT_FAMILY, 13), 
            show="●", 
            bg=config.THEME["bg_input"], 
            fg=config.THEME["text_primary"], 
            insertbackground=config.THEME["accent_cyan"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=config.THEME["border"],
            highlightcolor=config.THEME["accent_cyan"]
        )
        self.pin_entry.pack(fill="x", ipady=6, pady=(0, 15))
        self.pin_entry.bind("<FocusIn>", lambda e: self._set_active_entry(self.pin_entry))
        self.pin_entry.bind("<Return>", lambda e: self.do_login())

        # Error / Status Banner
        self.status_lbl = tk.Label(
            left_card, 
            text="", 
            font=config.FONTS["status"], 
            fg=config.THEME["danger"], 
            bg=config.THEME["bg_card"],
            wraplength=350,
            justify="left"
        )
        self.status_lbl.pack(fill="x", pady=(0, 10))

        # Main Action Buttons
        btn_login = tk.Button(
            left_card, 
            text="🔓 SECURE LOGIN", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["btn_primary"], 
            fg="#FFFFFF", 
            activebackground=config.THEME["btn_primary_hover"],
            activeforeground="#FFFFFF",
            relief="flat", 
            cursor="hand2", 
            pady=11,
            command=self.do_login
        )
        btn_login.pack(fill="x", pady=4)

        btn_register = tk.Button(
            left_card, 
            text="📝 CREATE NEW USER ACCOUNT", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_blue"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=11,
            command=lambda: self.controller.show_screen("RegistrationFrame")
        )
        btn_register.pack(fill="x", pady=4)

        sub_btns = tk.Frame(left_card, bg=config.THEME["bg_card"])
        sub_btns.pack(fill="x", pady=(6, 0))

        btn_clear = tk.Button(
            sub_btns, 
            text="CLEAR", 
            font=config.FONTS["body"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            pady=8,
            command=self.clear_fields
        )
        btn_clear.pack(side="left", fill="x", expand=True, padx=(0, 4))

        btn_exit = tk.Button(
            sub_btns, 
            text="EXIT", 
            font=config.FONTS["body"], 
            bg=config.THEME["btn_danger"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=8,
            command=self.controller.on_exit
        )
        btn_exit.pack(side="left", fill="x", expand=True, padx=(4, 0))

        self.active_entry = self.acc_entry
        self.acc_entry.focus_set()

        # Right Column: ATM Keypad & Multi-User Notice
        right_card = tk.Frame(
            main_content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=35, 
            pady=25
        )
        right_card.grid(row=0, column=1, sticky="nsew", padx=15, pady=10)

        tk.Label(
            right_card, 
            text="ATM TOUCH KEYPAD", 
            font=config.FONTS["header"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="center", pady=(0, 10))

        keypad_frame = tk.Frame(right_card, bg=config.THEME["bg_card"])
        keypad_frame.pack(anchor="center", pady=5)

        keys = [
            ['1', '2', '3'],
            ['4', '5', '6'],
            ['7', '8', '9'],
            ['⌫', '0', '✓']
        ]

        for r_idx, row in enumerate(keys):
            for c_idx, key in enumerate(row):
                if key == '✓':
                    cmd = self.do_login
                    btn_bg = config.THEME["success"]
                elif key == '⌫':
                    cmd = self.keypad_backspace
                    btn_bg = config.THEME["warning"]
                else:
                    cmd = lambda k=key: self.keypad_press(k)
                    btn_bg = config.THEME["bg_surface"]

                btn = tk.Button(
                    keypad_frame,
                    text=key,
                    font=config.FONTS["keypad"],
                    bg=btn_bg,
                    fg="#FFFFFF",
                    width=6,
                    height=2,
                    relief="flat",
                    cursor="hand2",
                    command=cmd
                )
                btn.grid(row=r_idx, column=c_idx, padx=6, pady=5)

        # Multi-User Biometric Notice
        bio_notice = tk.Frame(
            right_card, 
            bg=config.THEME["bg_surface"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=15, 
            pady=10
        )
        bio_notice.pack(fill="x", pady=(20, 0))

        tk.Label(
            bio_notice, 
            text="👥 MULTI-USER BIOMETRIC ISOLATION ACTIVE", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_surface"]
        ).pack(anchor="w")

        tk.Label(
            bio_notice, 
            text="Every account stores its own isolated face samples. Only the logged-in user's own face can unlock cash withdrawals.", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_surface"],
            wraplength=380,
            justify="left"
        ).pack(anchor="w", pady=(3, 0))

    def _set_active_entry(self, entry):
        self.active_entry = entry

    def keypad_press(self, char: str):
        if self.active_entry:
            self.active_entry.insert(tk.END, char)

    def keypad_backspace(self):
        if self.active_entry:
            current = self.active_entry.get()
            if current:
                self.active_entry.delete(len(current) - 1, tk.END)

    def autofill_demo(self):
        self.acc_entry.delete(0, tk.END)
        self.acc_entry.insert(0, config.DEMO_ACCOUNT_NUMBER)
        self.pin_entry.delete(0, tk.END)
        self.pin_entry.insert(0, config.DEMO_PIN)
        self.status_lbl.config(text="Demo credentials filled.", fg=config.THEME["accent_cyan"])

    def clear_fields(self):
        self.acc_entry.delete(0, tk.END)
        self.pin_entry.delete(0, tk.END)
        self.status_lbl.config(text="")
        self.acc_entry.focus_set()

    def do_login(self):
        acc = self.acc_entry.get()
        pin = self.pin_entry.get()

        success, msg, user = authenticate_credentials(acc, pin)
        if success:
            self.status_lbl.config(text=msg, fg=config.THEME["success"])
            self.controller.show_screen("DashboardFrame")
        else:
            self.status_lbl.config(text=f"❌ {msg}", fg=config.THEME["danger"])


# ==============================================================================
# 2. NEW USER REGISTRATION SCREEN
# ==============================================================================
class RegistrationFrame(tk.Frame):
    """Multi-User Registration Screen allowing new users to create accounts."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        HeaderBar(self, controller, show_user_pill=False)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=40, pady=15)

        card = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=35, 
            pady=20
        )
        card.pack(fill="both", expand=True, padx=60)

        tk.Label(
            card, 
            text="📝 CREATE NEW USER ACCOUNT", 
            font=config.FONTS["title"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            card, 
            text="Register your personal bank account. Face enrollment will follow immediately.", 
            font=config.FONTS["body"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(2, 15))

        # Form Grid Container
        form_grid = tk.Frame(card, bg=config.THEME["bg_card"])
        form_grid.pack(fill="x", pady=5)
        form_grid.columnconfigure(0, weight=1)
        form_grid.columnconfigure(1, weight=1)

        # 1. Full Name
        tk.Label(form_grid, text="FULL NAME *", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=0, column=0, sticky="w", padx=10, pady=(5, 2))
        self.name_entry = tk.Entry(form_grid, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.name_entry.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 2. Account Number
        tk.Label(form_grid, text="ACCOUNT NUMBER (Numeric) *", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=0, column=1, sticky="w", padx=10, pady=(5, 2))
        self.acc_entry = tk.Entry(form_grid, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.acc_entry.grid(row=1, column=1, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 3. 4-Digit PIN
        tk.Label(form_grid, text="4-DIGIT ATM PIN *", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=2, column=0, sticky="w", padx=10, pady=(5, 2))
        self.pin_entry = tk.Entry(form_grid, font=config.FONTS["body"], show="●", bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.pin_entry.grid(row=3, column=0, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 4. Confirm PIN
        tk.Label(form_grid, text="CONFIRM ATM PIN *", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=2, column=1, sticky="w", padx=10, pady=(5, 2))
        self.confirm_pin_entry = tk.Entry(form_grid, font=config.FONTS["body"], show="●", bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.confirm_pin_entry.grid(row=3, column=1, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 5. Initial Balance
        tk.Label(form_grid, text="INITIAL DEPOSIT BALANCE (₹)", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=4, column=0, sticky="w", padx=10, pady=(5, 2))
        self.balance_entry = tk.Entry(form_grid, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.balance_entry.insert(0, "10000")
        self.balance_entry.grid(row=5, column=0, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 6. Email (Optional)
        tk.Label(form_grid, text="EMAIL ADDRESS (Optional)", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=4, column=1, sticky="w", padx=10, pady=(5, 2))
        self.email_entry = tk.Entry(form_grid, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.email_entry.grid(row=5, column=1, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # 7. Phone (Optional)
        tk.Label(form_grid, text="PHONE NUMBER (Optional)", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"]).grid(row=6, column=0, sticky="w", padx=10, pady=(5, 2))
        self.phone_entry = tk.Entry(form_grid, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], insertbackground=config.THEME["accent_cyan"], relief="flat", highlightthickness=1, highlightbackground=config.THEME["border"])
        self.phone_entry.grid(row=7, column=0, sticky="ew", padx=10, pady=(0, 10), ipady=6)

        # Status Label
        self.status_lbl = tk.Label(
            card, 
            text="", 
            font=config.FONTS["status"], 
            fg=config.THEME["danger"], 
            bg=config.THEME["bg_card"],
            wraplength=700,
            justify="left"
        )
        self.status_lbl.pack(fill="x", pady=6)

        # Buttons
        btn_box = tk.Frame(card, bg=config.THEME["bg_card"])
        btn_box.pack(fill="x", pady=10)

        btn_submit = tk.Button(
            btn_box, 
            text="✨ REGISTER & PROCEED TO FACE ENROLLMENT", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["success"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=20, 
            pady=12,
            command=self.do_register
        )
        btn_submit.pack(side="left", fill="x", expand=True, padx=(0, 10))

        btn_cancel = tk.Button(
            btn_box, 
            text="BACK TO LOGIN", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            padx=20, 
            pady=12,
            command=lambda: self.controller.show_screen("LoginFrame")
        )
        btn_cancel.pack(side="left", padx=(10, 0))

    def do_register(self):
        full_name = self.name_entry.get()
        acc_num = self.acc_entry.get()
        pin = self.pin_entry.get()
        cpin = self.confirm_pin_entry.get()
        bal = self.balance_entry.get()
        email = self.email_entry.get()
        phone = self.phone_entry.get()

        success, msg, user = register_user(
            full_name=full_name,
            account_number=acc_num,
            pin=pin,
            confirm_pin=cpin,
            initial_balance_str=bal,
            email=email,
            phone=phone
        )

        if success:
            # Automatically establish active session and transition to Face Registration
            Session.login(user)
            messagebox.showinfo(
                "Account Created Successfully",
                f"🎉 Welcome to Nexus Secure Bank, {user['full_name']}!\n\n"
                f"Account Number: {user['account_number']}\n"
                f"Initial Balance: {config.CURRENCY_SYMBOL}{user['balance']:,.2f}\n\n"
                "Next Step: Let's register your biometric face profile."
            )
            self.controller.show_screen("FaceRegistrationFrame")
        else:
            self.status_lbl.config(text=f"❌ {msg}", fg=config.THEME["danger"])


# ==============================================================================
# 3. USER DASHBOARD SCREEN
# ==============================================================================
class DashboardFrame(tk.Frame):
    """
    Central Multi-User ATM Dashboard.
    Displays user profile, balance, security lock badge, and action grid.
    Withdrawal Money button is strictly DISABLED until face verification.
    """

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        user = Session.get_user()
        is_verified = Session.is_face_verified()
        has_face_registered = bool(user.get("face_registered", 0))

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=35, pady=15)

        # ---------------- Top Cards Banner ----------------
        top_cards = tk.Frame(content, bg=config.THEME["bg_dark"])
        top_cards.pack(fill="x", pady=(0, 15))
        top_cards.columnconfigure(0, weight=3)
        top_cards.columnconfigure(1, weight=2)

        # 1. Balance & User Info Card
        balance_card = tk.Frame(
            top_cards, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=25, 
            pady=16
        )
        balance_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        name = user.get("full_name", user.get("name", "User"))
        tk.Label(
            balance_card, 
            text=f"WELCOME, {name.upper()}", 
            font=config.FONTS["card_title"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        bal_val_str = f"{config.CURRENCY_SYMBOL}{user['balance']:,.2f}"
        tk.Label(
            balance_card, 
            text=bal_val_str, 
            font=config.FONTS["balance"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(3, 4))

        info_text = f"Acc: {mask_account_number(user['account_number'])}  |  Enrolled: {'Yes' if has_face_registered else 'Pending'}"
        tk.Label(
            balance_card, 
            text=info_text, 
            font=config.FONTS["small"], 
            fg=config.THEME["text_muted"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        # 2. Biometric Security Gate Status Card
        security_card = tk.Frame(
            top_cards, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=25, 
            pady=16
        )
        security_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        tk.Label(
            security_card, 
            text="FACE VERIFICATION & WITHDRAWAL GATE", 
            font=config.FONTS["card_title"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        if not has_face_registered:
            sec_badge_text = "⚠️ NO FACE REGISTERED"
            sec_badge_fg = config.THEME["warning"]
            sec_desc = "Please register your face before using face-protected withdrawal services."
        elif is_verified:
            sec_badge_text = "🟢 FACE VERIFIED - WITHDRAWAL UNLOCKED"
            sec_badge_fg = config.THEME["success"]
            sec_desc = "Logged-in user biometric confirmed. Money withdrawal is unlocked."
        else:
            sec_badge_text = "🔴 NOT VERIFIED - WITHDRAWAL LOCKED"
            sec_badge_fg = config.THEME["danger"]
            sec_desc = "Face verification required before cash withdrawal can be unlocked."

        tk.Label(
            security_card, 
            text=sec_badge_text, 
            font=config.FONTS["status"], 
            fg=sec_badge_fg, 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(4, 2))

        tk.Label(
            security_card, 
            text=sec_desc, 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"],
            wraplength=340,
            justify="left"
        ).pack(anchor="w")

        # ---------------- Quick Action Grid ----------------
        grid_container = tk.Frame(content, bg=config.THEME["bg_dark"])
        grid_container.pack(fill="both", expand=True)

        for i in range(3):
            grid_container.columnconfigure(i, weight=1)
        for i in range(3):
            grid_container.rowconfigure(i, weight=1)

        # Action 1: Face Verification
        self._create_action_card(
            grid_container, 
            row=0, col=0, 
            title="🔍 VERIFY MY FACE", 
            desc="Activate camera to verify your face and unlock cash withdrawal.",
            btn_text="VERIFY FACE NOW",
            btn_bg=config.THEME["accent_cyan"],
            command=self._handle_verification_navigation
        )

        # Action 2: Withdraw Money (LOCKED UNTIL VERIFIED)
        if is_verified:
            withdraw_btn_bg = config.THEME["success"]
            withdraw_btn_text = "💸 WITHDRAW CASH (UNLOCKED)"
            withdraw_cmd = lambda: self.controller.show_screen("WithdrawalFrame")
            withdraw_desc = "Select or enter cash withdrawal amount."
        else:
            withdraw_btn_bg = config.THEME["bg_surface"]
            withdraw_btn_text = "🔒 WITHDRAW CASH (LOCKED)"
            withdraw_cmd = self._blocked_withdrawal_alert
            withdraw_desc = "LOCKED! Complete Face Verification to unlock cash withdrawal."

        self._create_action_card(
            grid_container, 
            row=0, col=1, 
            title="💸 WITHDRAW MONEY", 
            desc=withdraw_desc,
            btn_text=withdraw_btn_text,
            btn_bg=withdraw_btn_bg,
            command=withdraw_cmd,
            highlight=(is_verified)
        )

        # Action 3: Deposit Money
        self._create_action_card(
            grid_container, 
            row=0, col=2, 
            title="📥 DEPOSIT MONEY", 
            desc="Deposit cash directly into your account with instant credit.",
            btn_text="DEPOSIT CASH",
            btn_bg=config.THEME["accent_blue"],
            command=lambda: self.controller.show_screen("DepositFrame")
        )

        # Action 4: Balance Inquiry
        self._create_action_card(
            grid_container, 
            row=1, col=0, 
            title="💳 BALANCE INQUIRY", 
            desc="View digital card view and detailed account balance slip.",
            btn_text="VIEW BALANCE",
            btn_bg=config.THEME["bg_surface"],
            command=lambda: self.controller.show_screen("BalanceInquiryFrame")
        )

        # Action 5: Mini Statement
        self._create_action_card(
            grid_container, 
            row=1, col=1, 
            title="📜 MINI STATEMENT", 
            desc="Review your recent 10 transactions and print instant slip.",
            btn_text="VIEW STATEMENT",
            btn_bg=config.THEME["bg_surface"],
            command=lambda: self.controller.show_screen("MiniStatementFrame")
        )

        # Action 6: Transaction History & CSV
        self._create_action_card(
            grid_container, 
            row=1, col=2, 
            title="📊 TRANSACTION HISTORY", 
            desc="Search, filter, and export full personal statements to CSV.",
            btn_text="MY HISTORY",
            btn_bg=config.THEME["bg_surface"],
            command=lambda: self.controller.show_screen("TransactionHistoryFrame")
        )

        # Action 7: AI Fraud & Analytics
        self._create_action_card(
            grid_container, 
            row=2, col=0, 
            title="📈 PERSONAL ANALYTICS", 
            desc="Visual Matplotlib charts for your account spending and risk.",
            btn_text="OPEN ANALYTICS",
            btn_bg=config.THEME["accent_purple"],
            command=lambda: self.controller.show_screen("AnalyticsFrame")
        )

        # Action 8: Register / Update Face Profile
        face_btn_label = "REGISTER MY FACE" if not has_face_registered else "UPDATE MY FACE DATA"
        self._create_action_card(
            grid_container, 
            row=2, col=1, 
            title="📷 FACE MANAGEMENT", 
            desc="Enroll or update your 5-sample biometric face profile.",
            btn_text=face_btn_label,
            btn_bg=config.THEME["bg_surface"],
            command=lambda: self.controller.show_screen("FaceRegistrationFrame")
        )

        # Action 9: Secure Logout
        self._create_action_card(
            grid_container, 
            row=2, col=2, 
            title="🚪 SECURE LOGOUT", 
            desc="End session, wipe memory, and lock all transaction privileges.",
            btn_text="LOGOUT",
            btn_bg=config.THEME["btn_danger"],
            command=self.do_logout
        )

    def _create_action_card(self, parent, row, col, title, desc, btn_text, btn_bg, command, highlight=False):
        card = tk.Frame(
            parent, 
            bg=config.THEME["bg_card"], 
            highlightthickness=2 if highlight else 1, 
            highlightbackground=config.THEME["success"] if highlight else config.THEME["border"],
            padx=16, 
            pady=12
        )
        card.grid(row=row, column=col, padx=7, pady=7, sticky="nsew")

        tk.Label(
            card, 
            text=title, 
            font=config.FONTS["card_title"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            card, 
            text=desc, 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"],
            wraplength=270,
            justify="left"
        ).pack(anchor="w", pady=(3, 8), fill="x", expand=True)

        btn = tk.Button(
            card, 
            text=btn_text, 
            font=config.FONTS["body_bold"], 
            bg=btn_bg, 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=12, 
            pady=8,
            command=command
        )
        btn.pack(fill="x", side="bottom")

    def _handle_verification_navigation(self):
        user = Session.get_user()
        if not bool(user.get("face_registered", 0)):
            messagebox.showwarning(
                "No Face Registered",
                "⚠️ You have not registered your face yet!\n\n"
                "Please click 'Register My Face' to capture your face samples before verification."
            )
            self.controller.show_screen("FaceRegistrationFrame")
            return
        self.controller.show_screen("FaceVerificationFrame")

    def _blocked_withdrawal_alert(self):
        messagebox.showwarning(
            "Security Lock Active",
            "⛔ MONEY WITHDRAWAL IS CURRENTLY LOCKED!\n\n"
            "Core Security Requirement:\n"
            "You MUST complete Face Verification before money withdrawal is permitted.\n\n"
            "Please click 'VERIFY MY FACE' to proceed."
        )

    def do_logout(self):
        Session.logout()
        self.controller.show_screen("LoginFrame")


# ==============================================================================
# 4. MULTI-USER FACE REGISTRATION SCREEN
# ==============================================================================
class FaceRegistrationFrame(tk.Frame):
    """
    Multi-User Face Enrollment screen.
    Captures 5 face samples and saves into data/registered_faces/<account_number>/face_1.jpg...
    and serialized profile face_data.pkl.
    """

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()
        self.collected_samples: List[np.ndarray] = []
        self.is_capturing = False

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=30, pady=15)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)

        # Left Column: Video Feed
        left_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=15, 
            pady=15
        )
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left_box, 
            text=f"📷 BIOMETRIC ENROLLMENT - ACCOUNT {self.user['account_number']}", 
            font=config.FONTS["header"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 10))

        self.video_canvas = tk.Label(left_box, bg="#000000", width=600, height=420)
        self.video_canvas.pack(fill="both", expand=True)

        # Right Column: Controls & Progress
        right_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=20, 
            pady=20
        )
        right_box.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        tk.Label(
            right_box, 
            text="ENROLLMENT INSTRUCTIONS", 
            font=config.FONTS["card_title"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        instructions = (
            f"1. Account: {self.user['account_number']} ({self.user.get('full_name', self.user.get('name', 'User'))})\n"
            f"2. Position your face in the center of the camera.\n"
            f"3. Click 'Capture Samples' to record {config.FACE_SAMPLES_REQUIRED} face frames.\n"
            f"4. Face images will be saved securely into your isolated folder."
        )
        tk.Label(
            right_box, 
            text=instructions, 
            font=config.FONTS["body"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"],
            justify="left",
            pady=10
        ).pack(anchor="w")

        # Progress
        self.progress_lbl = tk.Label(
            right_box, 
            text=f"Samples Collected: 0 / {config.FACE_SAMPLES_REQUIRED}", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        )
        self.progress_lbl.pack(anchor="w", pady=(10, 4))

        self.progress_bar = ttk.Progressbar(right_box, orient="horizontal", length=280, mode="determinate")
        self.progress_bar.pack(fill="x", pady=(0, 15))
        self.progress_bar["maximum"] = config.FACE_SAMPLES_REQUIRED

        self.status_lbl = tk.Label(
            right_box, 
            text="Camera initializing...", 
            font=config.FONTS["status"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"],
            wraplength=320,
            justify="left"
        )
        self.status_lbl.pack(anchor="w", pady=(0, 15))

        # Control Buttons
        self.btn_capture = tk.Button(
            right_box, 
            text="📸 START CAPTURE SAMPLES", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_cyan"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=12,
            command=self.start_sample_collection
        )
        self.btn_capture.pack(fill="x", pady=5)

        self.btn_save = tk.Button(
            right_box, 
            text="💾 SAVE FACE PROFILE", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["success"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=12,
            state="disabled",
            command=self.save_enrollment
        )
        self.btn_save.pack(fill="x", pady=5)

        btn_back = tk.Button(
            right_box, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_back.pack(fill="x", pady=5)

        self.after(200, self._init_camera)

    def _init_camera(self):
        started = self.controller.start_camera(self.process_video_frame)
        if started:
            self.status_lbl.config(text="Camera active. Look into camera and click 'Start Capture'.", fg=config.THEME["text_primary"])
        else:
            self.status_lbl.config(text="⚠️ Camera not detected or access denied.", fg=config.THEME["danger"])

    def process_video_frame(self, frame: np.ndarray):
        display_frame = frame.copy()
        faces = detect_faces(frame)

        for (x, y, w, h) in faces:
            color = (0, 255, 120) if len(faces) == 1 else (0, 0, 255)
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            label = "Face Detected" if len(faces) == 1 else "Multiple Faces!"
            cv2.putText(display_frame, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if self.is_capturing and len(faces) == 1:
            x, y, w, h = faces[0]
            face_crop = frame[y:y+h, x:x+w]
            self.collected_samples.append(face_crop)
            count = len(self.collected_samples)
            self.progress_bar["value"] = count
            self.progress_lbl.config(text=f"Samples Collected: {count} / {config.FACE_SAMPLES_REQUIRED}")

            if count >= config.FACE_SAMPLES_REQUIRED:
                self.is_capturing = False
                self.btn_capture.config(state="disabled")
                self.btn_save.config(state="normal")
                self.status_lbl.config(
                    text=f"✅ {config.FACE_SAMPLES_REQUIRED} samples collected! Click 'Save Face Profile'.",
                    fg=config.THEME["success"]
                )

        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = cv2.resize(rgb_frame, (580, 390))
        img = Image.fromarray(rgb_frame)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_canvas.imgtk = imgtk
        self.video_canvas.configure(image=imgtk)

    def start_sample_collection(self):
        self.collected_samples = []
        self.is_capturing = True
        self.btn_capture.config(state="disabled")
        self.status_lbl.config(text="Capturing biometric frames... Please hold steady.", fg=config.THEME["accent_cyan"])

    def save_enrollment(self):
        success, msg = save_user_face_profile(self.user["account_number"], self.collected_samples)
        if success:
            Session.refresh_user_data()
            messagebox.showinfo("Face Profile Saved", f"Biometric profile successfully registered for Account {self.user['account_number']}!\n\nYou can now verify your face to withdraw cash.")
            self.controller.show_screen("DashboardFrame")
        else:
            messagebox.showerror("Enrollment Error", f"Failed to save profile:\n{msg}")


# ==============================================================================
# 5. MULTI-USER FACE VERIFICATION SCREEN
# ==============================================================================
class FaceVerificationFrame(tk.Frame):
    """
    Live AI Biometric Verification screen.
    Compares live webcam feed ONLY against currently logged-in account's registered biometric record.
    Unlocks cash withdrawal for the active session upon verification success.
    """

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()
        self.last_result = None

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=30, pady=15)
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)

        # Left Column: Video Feed
        left_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=15, 
            pady=15
        )
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left_box, 
            text=f"🔍 LIVE BIOMETRIC VERIFICATION - ACCOUNT {self.user['account_number']}", 
            font=config.FONTS["header"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 10))

        self.video_canvas = tk.Label(left_box, bg="#000000", width=600, height=420)
        self.video_canvas.pack(fill="both", expand=True)

        # Right Column: Verification Results & HUD
        right_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=20, 
            pady=20
        )
        right_box.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        tk.Label(
            right_box, 
            text="VERIFY LOGGED-IN USER IDENTITY", 
            font=config.FONTS["card_title"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        # Security Status Pill
        self.badge_box = tk.Frame(right_box, bg=config.THEME["bg_surface"], padx=15, pady=12)
        self.badge_box.pack(fill="x", pady=(10, 15))

        self.badge_title = tk.Label(
            self.badge_box, 
            text="🔒 WITHDRAWAL ACCESS: LOCKED", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["danger"], 
            bg=config.THEME["bg_surface"]
        )
        self.badge_title.pack(anchor="w")

        self.badge_desc = tk.Label(
            self.badge_box, 
            text=f"Comparing live face with Account {self.user['account_number']}'s registered record.", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_surface"],
            wraplength=300,
            justify="left"
        )
        self.badge_desc.pack(anchor="w", pady=(3, 0))

        # Metrics Card
        metrics_box = tk.Frame(
            right_box, 
            bg=config.THEME["bg_input"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=12, 
            pady=10
        )
        metrics_box.pack(fill="x", pady=(0, 20))

        self.match_lbl = tk.Label(
            metrics_box, 
            text="Biometric Match Score: --", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_input"]
        )
        self.match_lbl.pack(anchor="w")

        self.thresh_lbl = tk.Label(
            metrics_box, 
            text=f"Required Security Threshold: {config.FACE_MATCH_THRESHOLD * 100:.0f}%", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_muted"], 
            bg=config.THEME["bg_input"]
        )
        self.thresh_lbl.pack(anchor="w", pady=(2, 0))

        # Action Buttons
        self.btn_verify = tk.Button(
            right_box, 
            text="⚡ SCAN & VERIFY MY FACE", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["btn_primary"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=12,
            command=self.trigger_verification
        )
        self.btn_verify.pack(fill="x", pady=6)

        self.btn_proceed_withdraw = tk.Button(
            right_box, 
            text="💸 PROCEED TO CASH WITHDRAWAL", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["success"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=12,
            state="disabled",
            command=lambda: self.controller.show_screen("WithdrawalFrame")
        )
        self.btn_proceed_withdraw.pack(fill="x", pady=6)

        btn_dashboard = tk.Button(
            right_box, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_dashboard.pack(fill="x", pady=6)

        self.after(200, self._init_camera)

    def _init_camera(self):
        started = self.controller.start_camera(self.process_video_frame)
        if not started:
            self.badge_title.config(text="⚠️ CAMERA ERROR", fg=config.THEME["danger"])
            self.badge_desc.config(text="Could not initialize webcam.")

    def process_video_frame(self, frame: np.ndarray):
        display_frame = frame.copy()
        faces = detect_faces(frame)

        for (x, y, w, h) in faces:
            if Session.is_face_verified():
                box_color = (0, 220, 100)
                lbl = "VERIFIED USER"
            elif len(faces) > 1:
                box_color = (0, 0, 255)
                lbl = "MULTIPLE FACES!"
            else:
                box_color = (255, 170, 0)
                lbl = "DETECTED FACE"

            cv2.rectangle(display_frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(display_frame, lbl, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = cv2.resize(rgb_frame, (580, 390))
        img = Image.fromarray(rgb_frame)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_canvas.imgtk = imgtk
        self.video_canvas.configure(image=imgtk)

    def trigger_verification(self):
        frame = self.controller.camera_frame_raw
        if frame is None:
            messagebox.showerror("Camera Error", "No active camera frame available for verification.")
            return

        result = verify_live_face_frame(self.user["account_number"], frame)
        self.last_result = result

        score_pct = f"{result.similarity_score * 100:.1f}%"
        self.match_lbl.config(text=f"Biometric Match Score: {score_pct}")

        if result.is_success:
            self.badge_title.config(text="🟢 WITHDRAWAL ACCESS: UNLOCKED", fg=config.THEME["success"])
            self.badge_desc.config(text=f"Identity: {self.user['account_number']} | Status: VERIFIED\nMatch Score: {score_pct}")
            self.btn_proceed_withdraw.config(state="normal")
            self.btn_verify.config(text="✅ VERIFIED - SCAN AGAIN IF NEEDED")
            messagebox.showinfo("Face Verification Successful", result.message)
        else:
            self.badge_title.config(text="🔴 WITHDRAWAL ACCESS: LOCKED", fg=config.THEME["danger"])
            self.badge_desc.config(text=result.message)
            self.btn_proceed_withdraw.config(state="disabled")
            messagebox.showerror("Face Verification Failed", result.message)


# ==============================================================================
# 6. WITHDRAW MONEY SCREEN
# ==============================================================================
class WithdrawalFrame(tk.Frame):
    """
    Cash withdrawal screen.
    STRICTLY ENFORCED: Money withdrawal is not allowed until face is verified!
    """

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        # MANDATORY SECURITY CHECK
        if not Session.is_logged_in() or not Session.is_face_verified():
            messagebox.showerror("Security Gate Block", "⛔ Access Denied! Face Verification is required before withdrawing cash.")
            self.controller.show_screen("DashboardFrame")
            return

        self.user = Session.get_user()

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=40, pady=20)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)

        # Left: Quick Cash Presets
        left_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=30, 
            pady=25
        )
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 15))

        tk.Label(
            left_box, 
            text="SELECT WITHDRAWAL AMOUNT", 
            font=config.FONTS["title"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            left_box, 
            text=f"Available Balance: {config.CURRENCY_SYMBOL}{self.user['balance']:,.2f}", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(4, 20))

        chips_frame = tk.Frame(left_box, bg=config.THEME["bg_card"])
        chips_frame.pack(fill="x", pady=(0, 20))
        chips_frame.columnconfigure(0, weight=1)
        chips_frame.columnconfigure(1, weight=1)

        amounts = [500, 1000, 2000, 5000, 10000, 20000]
        for idx, amt in enumerate(amounts):
            r = idx // 2
            c = idx % 2
            btn = tk.Button(
                chips_frame,
                text=f"{config.CURRENCY_SYMBOL}{amt:,}",
                font=config.FONTS["keypad"],
                bg=config.THEME["bg_surface"],
                fg="#FFFFFF",
                relief="flat",
                cursor="hand2",
                pady=12,
                command=lambda a=amt: self.set_amount(a)
            )
            btn.grid(row=r, column=c, padx=6, pady=6, sticky="nsew")

        # Right: Custom Amount Input & Dispense
        right_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=30, 
            pady=25
        )
        right_box.grid(row=0, column=1, sticky="nsew", padx=(15, 0))

        tk.Label(
            right_box, 
            text="CUSTOM WITHDRAWAL AMOUNT", 
            font=config.FONTS["header"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            right_box, 
            text="Enter amount to withdraw from your account.", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(2, 15))

        self.amount_entry = tk.Entry(
            right_box, 
            font=(config.FONT_FAMILY, 20, "bold"), 
            bg=config.THEME["bg_input"], 
            fg=config.THEME["accent_cyan"], 
            insertbackground=config.THEME["accent_cyan"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=config.THEME["border"],
            highlightcolor=config.THEME["accent_cyan"],
            justify="center"
        )
        self.amount_entry.pack(fill="x", ipady=10, pady=(0, 20))
        self.amount_entry.insert(0, "2000")

        sec_box = tk.Frame(right_box, bg=config.THEME["bg_surface"], padx=12, pady=10)
        sec_box.pack(fill="x", pady=(0, 20))
        tk.Label(
            sec_box, 
            text="🛡️ Biometric Status: LOGGED-IN USER VERIFIED [OK]", 
            font=config.FONTS["small"], 
            fg=config.THEME["success"], 
            bg=config.THEME["bg_surface"]
        ).pack(anchor="w")

        btn_submit = tk.Button(
            right_box, 
            text="💵 DISPENSE CASH", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["success"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=14,
            command=self.execute_withdrawal
        )
        btn_submit.pack(fill="x", pady=6)

        btn_cancel = tk.Button(
            right_box, 
            text="CANCEL / DASHBOARD", 
            font=config.FONTS["body"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_cancel.pack(fill="x", pady=6)

    def set_amount(self, amt: float):
        self.amount_entry.delete(0, tk.END)
        self.amount_entry.insert(0, str(int(amt)))

    def execute_withdrawal(self, override_risk_warning=False):
        raw_val = self.amount_entry.get().strip()
        try:
            amount = float(raw_val)
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid numeric withdrawal amount.")
            return

        success, msg, tx_data = process_withdrawal(
            account_number=self.user["account_number"],
            amount=amount,
            force_override_fraud_warning=override_risk_warning
        )

        if not success:
            if tx_data and tx_data.get("is_risk_warning"):
                confirm = messagebox.askyesno(
                    "⚠️ AI Risk Warning (Confirmation Required)",
                    f"AI Risk Predictor Score: {tx_data['risk_score']*100:.0f}%\n"
                    f"Classification: {tx_data['risk_status']}\n"
                    f"Notice: {tx_data['risk_explanation']}\n\n"
                    f"Do you wish to authorize this transaction anyway?",
                    icon="warning"
                )
                if confirm:
                    self.execute_withdrawal(override_risk_warning=True)
                return
            else:
                messagebox.showerror("Withdrawal Failed", msg)
                return

        ReceiptDialog(self, tx_data, is_withdrawal=True, on_close=lambda: self.controller.show_screen("DashboardFrame"))


# ==============================================================================
# 7. DEPOSIT MONEY SCREEN
# ==============================================================================
class DepositFrame(tk.Frame):
    """Cash Deposit screen."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=40, pady=25)
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)

        left_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=30, 
            pady=25
        )
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 15))

        tk.Label(
            left_box, 
            text="CASH DEPOSIT TERMINAL", 
            font=config.FONTS["title"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            left_box, 
            text=f"Current Balance: {config.CURRENCY_SYMBOL}{self.user['balance']:,.2f}", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(4, 20))

        chips_frame = tk.Frame(left_box, bg=config.THEME["bg_card"])
        chips_frame.pack(fill="x", pady=(0, 20))
        chips_frame.columnconfigure(0, weight=1)
        chips_frame.columnconfigure(1, weight=1)

        presets = [1000, 2000, 5000, 10000, 25000, 50000]
        for idx, amt in enumerate(presets):
            r = idx // 2
            c = idx % 2
            btn = tk.Button(
                chips_frame,
                text=f"+ {config.CURRENCY_SYMBOL}{amt:,}",
                font=config.FONTS["keypad"],
                bg=config.THEME["bg_surface"],
                fg="#FFFFFF",
                relief="flat",
                cursor="hand2",
                pady=12,
                command=lambda a=amt: self.set_amount(a)
            )
            btn.grid(row=r, column=c, padx=6, pady=6, sticky="nsew")

        right_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=30, 
            pady=25
        )
        right_box.grid(row=0, column=1, sticky="nsew", padx=(15, 0))

        tk.Label(
            right_box, 
            text="ENTER DEPOSIT AMOUNT", 
            font=config.FONTS["header"], 
            fg=config.THEME["text_primary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            right_box, 
            text="Insert currency notes into the ATM cash deposit slot.", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_secondary"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(2, 15))

        self.amount_entry = tk.Entry(
            right_box, 
            font=(config.FONT_FAMILY, 20, "bold"), 
            bg=config.THEME["bg_input"], 
            fg=config.THEME["accent_cyan"], 
            insertbackground=config.THEME["accent_cyan"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=config.THEME["border"],
            highlightcolor=config.THEME["accent_cyan"],
            justify="center"
        )
        self.amount_entry.pack(fill="x", ipady=10, pady=(0, 20))
        self.amount_entry.insert(0, "5000")

        btn_deposit = tk.Button(
            right_box, 
            text="📥 CONFIRM DEPOSIT", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_blue"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=14,
            command=self.execute_deposit
        )
        btn_deposit.pack(fill="x", pady=6)

        btn_cancel = tk.Button(
            right_box, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_cancel.pack(fill="x", pady=6)

    def set_amount(self, amt: float):
        self.amount_entry.delete(0, tk.END)
        self.amount_entry.insert(0, str(int(amt)))

    def execute_deposit(self):
        raw_val = self.amount_entry.get().strip()
        try:
            amount = float(raw_val)
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid numeric deposit amount.")
            return

        success, msg, tx_data = process_deposit(self.user["account_number"], amount)
        if not success:
            messagebox.showerror("Deposit Failed", msg)
            return

        ReceiptDialog(self, tx_data, is_withdrawal=False, on_close=lambda: self.controller.show_screen("DashboardFrame"))


# ==============================================================================
# 8. BALANCE INQUIRY SCREEN
# ==============================================================================
class BalanceInquiryFrame(tk.Frame):
    """Digital ATM Card view with balance breakdown."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()
        summary = get_account_summary(self.user["account_number"])
        name = self.user.get("full_name", self.user.get("name", "User"))

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=40, pady=25)

        center_box = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=35, 
            pady=30
        )
        center_box.pack(anchor="center", fill="x", expand=True, padx=80)

        card_visual = tk.Frame(
            center_box, 
            bg="#102A43", 
            highlightthickness=2, 
            highlightbackground=config.THEME["accent_cyan"],
            padx=30, 
            pady=25
        )
        card_visual.pack(fill="x", pady=(0, 25))

        tk.Label(
            card_visual, 
            text=f"NEXUS PLATINUM DEBIT CARD  |  {config.BANK_NAME}", 
            font=config.FONTS["card_title"], 
            fg=config.THEME["accent_cyan"], 
            bg="#102A43"
        ).pack(anchor="w")

        tk.Label(
            card_visual, 
            text="📶 💳 EMV CHIP SECURED", 
            font=config.FONTS["small"], 
            fg=config.THEME["text_muted"], 
            bg="#102A43"
        ).pack(anchor="w", pady=(4, 15))

        tk.Label(
            card_visual, 
            text=f"CARD NO:  {mask_account_number(self.user['account_number'])}", 
            font=(config.FONT_FAMILY, 15, "bold"), 
            fg="#FFFFFF", 
            bg="#102A43"
        ).pack(anchor="w", pady=(0, 10))

        bot_row = tk.Frame(card_visual, bg="#102A43")
        bot_row.pack(fill="x")

        tk.Label(
            bot_row, 
            text=f"HOLDER: {name.upper()}", 
            font=config.FONTS["body_bold"], 
            fg=config.THEME["text_secondary"], 
            bg="#102A43"
        ).pack(side="left")

        tk.Label(
            bot_row, 
            text=f"BAL: {config.CURRENCY_SYMBOL}{self.user['balance']:,.2f}", 
            font=(config.FONT_FAMILY, 18, "bold"), 
            fg=config.THEME["success"], 
            bg="#102A43"
        ).pack(side="right")

        details_box = tk.Frame(center_box, bg=config.THEME["bg_card"])
        details_box.pack(fill="x", pady=(0, 20))

        last_tx = summary.get("last_transaction")
        last_tx_str = f"{last_tx['transaction_type']} of {config.CURRENCY_SYMBOL}{last_tx['amount']:,.2f} on {last_tx['date']}" if last_tx else "No previous transactions"

        details = [
            ("Account Number", self.user["account_number"]),
            ("Account Holder", name),
            ("Total Available Balance", f"{config.CURRENCY_SYMBOL}{self.user['balance']:,.2f}"),
            ("Biometric Registration", "Enrolled & Active" if self.user.get("face_registered") else "Not Enrolled"),
            ("Last Transaction", last_tx_str),
            ("Inquiry Timestamp", summary["as_of_time"])
        ]

        for lbl, val in details:
            row = tk.Frame(details_box, bg=config.THEME["bg_card"])
            row.pack(fill="x", pady=3)
            tk.Label(row, text=lbl + ":", font=config.FONTS["body_bold"], fg=config.THEME["text_secondary"], bg=config.THEME["bg_card"], width=24, anchor="w").pack(side="left")
            tk.Label(row, text=val, font=config.FONTS["body"], fg=config.THEME["text_primary"], bg=config.THEME["bg_card"], anchor="w").pack(side="left")

        btn_box = tk.Frame(center_box, bg=config.THEME["bg_card"])
        btn_box.pack(fill="x", pady=10)

        btn_back = tk.Button(
            btn_box, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_cyan"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=20, 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_back.pack(side="left", fill="x", expand=True, padx=4)


# ==============================================================================
# 9. MINI STATEMENT SCREEN
# ==============================================================================
class MiniStatementFrame(tk.Frame):
    """Displays last 10 transactions belonging only to the logged-in user."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=35, pady=20)

        card = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=25, 
            pady=20
        )
        card.pack(fill="both", expand=True)

        tk.Label(
            card, 
            text="📜 RECENT MINI STATEMENT (LATEST 10 TRANSACTIONS)", 
            font=config.FONTS["title"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 15))

        columns = ("tx_id", "date", "time", "type", "amount", "balance", "risk")
        self.tree = ttk.Treeview(card, columns=columns, show="headings", height=10)

        self.tree.heading("tx_id", text="Transaction ID")
        self.tree.heading("date", text="Date")
        self.tree.heading("time", text="Time")
        self.tree.heading("type", text="Type")
        self.tree.heading("amount", text="Amount (₹)")
        self.tree.heading("balance", text="Balance After (₹)")
        self.tree.heading("risk", text="AI Risk Status")

        self.tree.column("tx_id", width=180, anchor="w")
        self.tree.column("date", width=100, anchor="center")
        self.tree.column("time", width=90, anchor="center")
        self.tree.column("type", width=110, anchor="center")
        self.tree.column("amount", width=130, anchor="e")
        self.tree.column("balance", width=140, anchor="e")
        self.tree.column("risk", width=120, anchor="center")

        self.tree.tag_configure("deposit", foreground=config.THEME["success"])
        self.tree.tag_configure("withdrawal", foreground=config.THEME["danger"])
        self.tree.tag_configure("suspicious", foreground=config.THEME["warning"])

        self.tree.pack(fill="both", expand=True, pady=(0, 15))

        self._load_mini_statement()

        btn_box = tk.Frame(card, bg=config.THEME["bg_card"])
        btn_box.pack(fill="x")

        btn_back = tk.Button(
            btn_box, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_cyan"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=20, 
            pady=10,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_back.pack(side="left")

    def _load_mini_statement(self):
        txs = get_account_mini_statement(self.user["account_number"], count=10)
        for t in txs:
            tag = "deposit" if t["transaction_type"] == "DEPOSIT" else "withdrawal"
            if t["risk_status"] == "SUSPICIOUS":
                tag = "suspicious"

            self.tree.insert("", "end", values=(
                t["transaction_id"],
                t["date"],
                t["time"],
                t["transaction_type"],
                f"₹{t['amount']:,.2f}",
                f"₹{t['balance_after']:,.2f}",
                t["risk_status"]
            ), tags=(tag,))


# ==============================================================================
# 10. TRANSACTION HISTORY & CSV EXPORT SCREEN
# ==============================================================================
class TransactionHistoryFrame(tk.Frame):
    """Personalized transaction history with filters and CSV statement export."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()

        HeaderBar(self, controller, show_user_pill=True)

        content = tk.Frame(self, bg=config.THEME["bg_dark"])
        content.pack(fill="both", expand=True, padx=30, pady=15)

        card = tk.Frame(
            content, 
            bg=config.THEME["bg_card"], 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=20, 
            pady=15
        )
        card.pack(fill="both", expand=True)

        top_bar = tk.Frame(card, bg=config.THEME["bg_card"])
        top_bar.pack(fill="x", pady=(0, 10))

        tk.Label(
            top_bar, 
            text="📊 MY TRANSACTION HISTORY & STATEMENT EXPORT", 
            font=config.FONTS["header"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_card"]
        ).pack(side="left")

        filter_box = tk.Frame(card, bg=config.THEME["bg_surface"], padx=10, pady=8)
        filter_box.pack(fill="x", pady=(0, 10))

        tk.Label(filter_box, text="Filter Type:", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_surface"]).pack(side="left", padx=5)
        self.type_var = tk.StringVar(value="ALL")
        type_cb = ttk.Combobox(filter_box, textvariable=self.type_var, values=["ALL", "DEPOSIT", "WITHDRAWAL"], state="readonly", width=12)
        type_cb.pack(side="left", padx=5)
        type_cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_data())

        tk.Label(filter_box, text="Search ID/Desc:", font=config.FONTS["body_bold"], fg=config.THEME["text_primary"], bg=config.THEME["bg_surface"]).pack(side="left", padx=(15, 5))
        self.search_entry = tk.Entry(filter_box, font=config.FONTS["body"], bg=config.THEME["bg_input"], fg=config.THEME["text_primary"], width=18)
        self.search_entry.pack(side="left", padx=5)
        self.search_entry.bind("<KeyRelease>", lambda e: self.refresh_data())

        btn_refresh = tk.Button(
            filter_box, 
            text="🔄 Refresh", 
            font=config.FONTS["small"], 
            bg=config.THEME["accent_blue"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=10, 
            command=self.refresh_data
        )
        btn_refresh.pack(side="left", padx=10)

        btn_csv = tk.Button(
            filter_box, 
            text="📥 Export My Statement to CSV", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["success"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=12, 
            pady=4,
            command=self.export_csv
        )
        btn_csv.pack(side="right", padx=5)

        tree_frame = tk.Frame(card, bg=config.THEME["bg_card"])
        tree_frame.pack(fill="both", expand=True, pady=(0, 10))

        columns = ("tx_id", "date", "time", "type", "amount", "balance", "risk", "desc")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=12)

        self.tree.heading("tx_id", text="Transaction ID")
        self.tree.heading("date", text="Date")
        self.tree.heading("time", text="Time")
        self.tree.heading("type", text="Type")
        self.tree.heading("amount", text="Amount (₹)")
        self.tree.heading("balance", text="Balance (₹)")
        self.tree.heading("risk", text="Risk Status")
        self.tree.heading("desc", text="Description")

        self.tree.column("tx_id", width=170, anchor="w")
        self.tree.column("date", width=95, anchor="center")
        self.tree.column("time", width=85, anchor="center")
        self.tree.column("type", width=105, anchor="center")
        self.tree.column("amount", width=120, anchor="e")
        self.tree.column("balance", width=130, anchor="e")
        self.tree.column("risk", width=110, anchor="center")
        self.tree.column("desc", width=190, anchor="w")

        self.tree.tag_configure("deposit", foreground=config.THEME["success"])
        self.tree.tag_configure("withdrawal", foreground=config.THEME["danger"])
        self.tree.tag_configure("suspicious", foreground=config.THEME["warning"])

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        btn_back = tk.Button(
            card, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_cyan"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=20, 
            pady=8,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_back.pack(side="left")

        self.refresh_data()

    def refresh_data(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        tx_type = self.type_var.get()
        search = self.search_entry.get().strip()

        txs = get_transactions(self.user["account_number"], tx_type=tx_type, search_query=search)
        for t in txs:
            tag = "deposit" if t["transaction_type"] == "DEPOSIT" else "withdrawal"
            if t["risk_status"] == "SUSPICIOUS":
                tag = "suspicious"

            self.tree.insert("", "end", values=(
                t["transaction_id"],
                t["date"],
                t["time"],
                t["transaction_type"],
                f"₹{t['amount']:,.2f}",
                f"₹{t['balance_after']:,.2f}",
                t["risk_status"],
                t.get("description", "")
            ), tags=(tag,))

    def export_csv(self):
        success, path_or_err = export_transactions_to_csv(self.user["account_number"])
        if success:
            messagebox.showinfo("Export Successful", f"Your personal statement was exported to:\n\n{path_or_err}")
        else:
            messagebox.showerror("Export Failed", f"Could not export CSV:\n{path_or_err}")


# ==============================================================================
# 11. PERSONAL ANALYTICS SCREEN
# ==============================================================================
class AnalyticsFrame(tk.Frame):
    """Embeds 6-chart Matplotlib figure strictly for the logged-in user."""

    def __init__(self, parent, controller):
        super().__init__(parent, bg=config.THEME["bg_dark"])
        self.controller = controller

        if not Session.is_logged_in():
            self.controller.show_screen("LoginFrame")
            return

        self.user = Session.get_user()

        HeaderBar(self, controller, show_user_pill=True)

        top_controls = tk.Frame(self, bg=config.THEME["bg_dark"], padx=20, pady=10)
        top_controls.pack(fill="x")

        tk.Label(
            top_controls, 
            text="📈 PERSONAL AI TRANSACTION INTELLIGENCE & RISK DASHBOARD", 
            font=config.FONTS["header"], 
            fg=config.THEME["accent_cyan"], 
            bg=config.THEME["bg_dark"]
        ).pack(side="left")

        btn_refresh = tk.Button(
            top_controls, 
            text="🔄 Refresh Charts", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_blue"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            padx=12, 
            pady=4,
            command=self.render_charts
        )
        btn_refresh.pack(side="right", padx=6)

        btn_back = tk.Button(
            top_controls, 
            text="BACK TO DASHBOARD", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["bg_surface"], 
            fg=config.THEME["text_primary"], 
            relief="flat", 
            cursor="hand2", 
            padx=12, 
            pady=4,
            command=lambda: self.controller.show_screen("DashboardFrame")
        )
        btn_back.pack(side="right", padx=6)

        self.chart_container = tk.Frame(self, bg=config.THEME["bg_dark"])
        self.chart_container.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        self.canvas_widget = None
        self.render_charts()

    def render_charts(self):
        if self.canvas_widget:
            self.canvas_widget.get_tk_widget().destroy()

        fig = create_analytics_figure(self.user["account_number"])
        self.canvas_widget = FigureCanvasTkAgg(fig, master=self.chart_container)
        self.canvas_widget.draw()
        self.canvas_widget.get_tk_widget().pack(fill="both", expand=True)


# ==============================================================================
# 12. RECEIPT MODAL
# ==============================================================================
class ReceiptDialog(tk.Toplevel):
    """Monospace digital ATM transaction receipt dialog."""

    def __init__(self, parent, tx_data: Dict[str, Any], is_withdrawal: bool = False, on_close=None):
        super().__init__(parent)
        self.title(f"{config.BANK_NAME} - Transaction Receipt")
        self.geometry("520x620")
        self.resizable(False, False)
        self.configure(bg=config.THEME["bg_dark"])
        self.on_close = on_close

        self.transient(parent)
        self.grab_set()

        receipt_text = generate_receipt_text(tx_data)
        top_color = config.THEME["success"] if is_withdrawal else config.THEME["accent_blue"]
        title_text = "💸 CASH WITHDRAWAL SUCCESSFUL" if is_withdrawal else "📥 DEPOSIT COMPLETED"

        tk.Label(
            self, 
            text=title_text, 
            font=config.FONTS["title"], 
            fg=top_color, 
            bg=config.THEME["bg_dark"]
        ).pack(pady=(15, 10))

        slip_box = tk.Frame(
            self, 
            bg="#0D1929", 
            highlightthickness=1, 
            highlightbackground=config.THEME["border"],
            padx=15, 
            pady=15
        )
        slip_box.pack(fill="both", expand=True, padx=25, pady=5)

        txt = tk.Text(
            slip_box, 
            bg="#0D1929", 
            fg="#00FFA2", 
            font=("Courier New", 10), 
            relief="flat", 
            wrap="none"
        )
        txt.insert("1.0", receipt_text)
        txt.config(state="disabled")
        txt.pack(fill="both", expand=True)

        btn_box = tk.Frame(self, bg=config.THEME["bg_dark"], pady=12)
        btn_box.pack(fill="x", padx=25)

        btn_done = tk.Button(
            btn_box, 
            text="DONE / BACK TO DASHBOARD", 
            font=config.FONTS["body_bold"], 
            bg=config.THEME["accent_cyan"], 
            fg="#FFFFFF", 
            relief="flat", 
            cursor="hand2", 
            pady=10,
            command=self._close_modal
        )
        btn_done.pack(fill="x")

        self.protocol("WM_DELETE_WINDOW", self._close_modal)

    def _close_modal(self):
        self.grab_release()
        self.destroy()
        if self.on_close:
            self.on_close()
