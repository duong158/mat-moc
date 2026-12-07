"""Matmoc desktop demo."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageOps, ImageTk

from app import load_recognizer
from face_mesh import analyze_face, create_landmarker, render_mesh, save_comparison, save_graph
from gallery import MAX_BATCH, FaceDirectory, read_photo_path


SAMPLE = Path(__file__).with_name("examples") / "s1-9.png"
BACKGROUND = "#F1F4F2"
SURFACE = "#FFFFFF"
INK = "#172E28"
MUTED = "#52665F"
ACCENT = "#146750"
PREVIEW = "#E7EEEA"
IMAGE_TYPES = [("Ảnh", "*.png *.jpg *.jpeg *.webp *.bmp *.pgm"), ("Tất cả tệp", "*.*")]


class Matmoc:
    def __init__(self, window):
        self.window = window
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.result = None
        self.source = None
        self.images = []
        self.recognizer = None
        self.directory = FaceDirectory()

        window.title("matmoc · Tra cứu khuôn mặt")
        window.geometry("1000x680")
        window.minsize(690, 490)
        window.configure(bg=BACKGROUND)
        window.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 11), padding=(15, 10),
                        background=SURFACE, foreground=INK, bordercolor="#B8C8C0")
        style.map("TButton", background=[("active", PREVIEW)],
                  foreground=[("disabled", MUTED)], bordercolor=[("focus", ACCENT)])
        style.configure("Primary.TButton", background=ACCENT, foreground="white",
                        bordercolor=ACCENT)
        style.map("Primary.TButton", background=[("disabled", PREVIEW), ("active", "#105240")],
                  bordercolor=[("focus", INK)])

        header = tk.Frame(window, bg=BACKGROUND)
        header.pack(fill="x", padx=28, pady=(24, 18))
        tk.Label(header, text="matmoc", font=("Segoe UI", 12, "bold"),
                 fg=ACCENT, bg=BACKGROUND).pack(anchor="w")
        tk.Label(header, text="Tra cứu khuôn mặt", font=("Segoe UI", 29, "bold"),
                 fg=INK, bg=BACKGROUND).pack(anchor="w")

        toolbar = tk.Frame(window, bg=BACKGROUND)
        toolbar.pack(fill="x", padx=28, pady=(0, 14))
        self.open_button = ttk.Button(toolbar, text="Tra cứu ảnh", style="Primary.TButton",
                                      command=self.choose_image)
        self.people_button = ttk.Button(toolbar, text="Hồ sơ",
                                        command=self.show_profiles)
        self.sample_button = ttk.Button(toolbar, text="Demo ORL", command=self.load_demo)
        self.png_button = ttk.Button(toolbar, text="Lưu PNG", command=lambda: self.export("png"))
        self.json_button = ttk.Button(toolbar, text="Xuất JSON", command=lambda: self.export("json"))
        for button in (self.open_button, self.people_button, self.sample_button,
                       self.png_button, self.json_button):
            button.pack(side="left", padx=(0, 8))

        panels = tk.Frame(window, bg=BACKGROUND)
        panels.pack(fill="both", expand=True, padx=28)
        panels.rowconfigure(0, weight=1)
        panels.columnconfigure((0, 1), weight=1, uniform="preview")
        self.canvases = []
        for index, title in enumerate(("Ảnh gốc", "Lưới điểm mốc")):
            card = tk.Frame(panels, bg=SURFACE, highlightbackground="#C9D5CE", highlightthickness=1)
            card.grid(row=0, column=index, sticky="nsew", padx=((0, 6) if index == 0 else (6, 0)))
            tk.Label(card, text=title, font=("Segoe UI", 12, "bold"),
                     fg=INK, bg=SURFACE).pack(anchor="w", padx=14, pady=(10, 9))
            canvas = tk.Canvas(card, bg=PREVIEW, highlightthickness=0, width=1, height=1)
            canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
            canvas.bind("<Configure>", self.redraw)
            self.canvases.append(canvas)

        self.status = tk.StringVar(value="Mở Hồ sơ để đăng ký người, sau đó tra cứu bằng một ảnh khác.")
        self.identity = tk.StringVar()
        tk.Label(window, textvariable=self.identity, anchor="w", fg=INK,
                 bg=BACKGROUND, font=("Segoe UI", 12, "bold")).pack(fill="x", padx=28, pady=(10, 0))
        self.status_label = tk.Label(window, textvariable=self.status, anchor="w",
                                     fg=MUTED, bg=BACKGROUND, font=("Segoe UI", 11))
        self.status_label.pack(fill="x", padx=28, pady=(11, 15))
        self.set_buttons()
        self.open_button.focus_set()
        window.bind("<Control-o>", lambda event: self.choose_image())

    def set_buttons(self):
        busy = self.pending is not None
        for button in (self.open_button, self.people_button, self.sample_button):
            button.configure(state="disabled" if busy else "normal")
        for button in (self.png_button, self.json_button):
            button.configure(state="normal" if self.result else "disabled")

    def choose_image(self):
        if self.pending is not None:
            return
        filename = filedialog.askopenfilename(
            parent=self.window, title="Chọn ảnh chân dung",
            filetypes=IMAGE_TYPES,
        )
        if filename:
            self.load(Path(filename))

    def show_profiles(self):
        Profiles(self.window, self.directory, self.executor)

    def load_demo(self):
        self.load(SAMPLE, orl=True)

    def load(self, path, orl=False):
        if self.pending is not None:
            return
        self.source = path
        self.result = None
        self.identity.set("")
        self.status.set("Đang phân tích khuôn mặt…")
        self.status_label.configure(fg=MUTED)
        self.pending = self.executor.submit(self.analyze, path, orl)
        self.set_buttons()
        self.redraw()
        self.window.after(50, self.finish)

    def analyze(self, path, orl):
        if not orl:
            data = read_photo_path(path)
            [(photo, vector, landmarks)] = self.directory.encode([(path.name, data)])
            result = render_mesh(photo, landmarks)
            match = self.directory.search(vector)
            if match.status == "empty":
                return result, "Chưa có hồ sơ. Mở Hồ sơ để đăng ký người."
            if match.status == "unknown":
                return result, f"Không tìm thấy người phù hợp · Điểm {match.score:.3f}"
            return result, f"{match.profile.name} · Hồ sơ #{match.profile.id} · Điểm {match.score:.3f}"
        result = analyze_face(path)
        try:
            if self.recognizer is None:
                self.recognizer = load_recognizer()
            with create_landmarker() as detector:
                person = self.recognizer.predict(path, detector)
        except Exception as error:
            return result, f"Không thể đối chiếu với SQLite. {error}"
        return result, f"Dự đoán trong bộ mẫu ORL · s{person}"

    def finish(self):
        if not self.pending.done():
            self.window.after(50, self.finish)
            return
        try:
            self.result, identity = self.pending.result()
        except ValueError as error:
            self.show_error(str(error))
        except ImportError:
            self.show_error("Thiếu MediaPipe. Hãy cài các thư viện theo README.")
        except Exception:
            self.show_error("Không đọc được ảnh hoặc model. Hãy kiểm tra tệp rồi thử lại.")
        else:
            graph = self.result[2]
            self.identity.set(identity)
            self.status.set(f"{self.source.name}  ·  {len(graph['nodes'])} điểm mốc  ·  "
                            f"{len(graph['edges'])} cạnh")
        self.pending = None
        self.set_buttons()
        self.redraw()

    def redraw(self, event=None):
        self.images.clear()
        for index, canvas in enumerate(self.canvases):
            canvas.delete("all")
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if self.result and width > 1 and height > 1:
                display = ImageOps.contain(self.result[index], (width, height), Image.Resampling.LANCZOS)
                preview = ImageTk.PhotoImage(display, master=self.window)
                self.images.append(preview)
                canvas.create_image(width // 2, height // 2, image=preview)
            else:
                message = "Đang xử lý ảnh…" if self.pending else "Chưa có ảnh"
                canvas.create_text(width // 2, height // 2, text=message,
                                   fill=MUTED, font=("Segoe UI", 12))

    def export(self, extension):
        filename = filedialog.asksaveasfilename(
            parent=self.window, title=f"Lưu {extension.upper()}",
            initialfile=f"{self.source.stem}-mesh.{extension}",
            defaultextension=f".{extension}",
            filetypes=[(extension.upper(), f"*.{extension}")],
        )
        if not filename:
            return
        output = Path(filename)
        if output.resolve() == self.source.resolve():
            self.show_error("Hãy chọn tên khác để giữ ảnh gốc.")
            return
        preview, overlay, graph = self.result
        try:
            if extension == "png":
                save_comparison(output, preview, overlay)
            else:
                save_graph(output, graph)
        except OSError as error:
            self.show_error(f"Không lưu được tệp. {error.strerror or error}")
        else:
            self.status_label.configure(fg=MUTED)
            self.status.set(f"Đã lưu {output.name}")

    def show_error(self, message):
        self.status_label.configure(fg="#A42629")
        self.status.set(message)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.window.destroy()


class Profiles:
    def __init__(self, parent, directory, executor):
        self.directory = directory
        self.executor = executor
        self.pending = None
        self.window = tk.Toplevel(parent)
        self.window.title("Hồ sơ khuôn mặt")
        self.window.geometry("650x420")
        self.window.minsize(565, 330)
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda event: self.close())

        bar = ttk.Frame(self.window, padding=(14, 14, 14, 8))
        bar.pack(fill="x")
        self.register_button = ttk.Button(bar, text="Đăng ký người", style="Primary.TButton",
                                          command=self.register)
        self.register_button.pack(side="left", padx=(0, 8))
        self.actions = []
        for label, command in (("Thêm ảnh", self.add_photos), ("Đổi tên", self.rename),
                               ("Xóa hồ sơ", self.delete)):
            button = ttk.Button(bar, text=label, command=command)
            button.pack(side="left", padx=(0, 8))
            self.actions.append(button)
        frame = ttk.Frame(self.window, padding=(14, 0))
        frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(frame, columns=("name", "count", "id"),
                                  show="headings", selectmode="browse")
        for column, label, width in (("name", "Tên", 300), ("count", "Số ảnh", 85),
                                     ("id", "Mã hồ sơ", 95)):
            self.table.heading(column, text=label)
            self.table.column(column, width=width, minwidth=60, stretch=column == "name")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", lambda event: self.set_buttons())
        self.status = tk.StringVar()
        ttk.Label(self.window, textvariable=self.status, wraplength=520,
                  padding=(14, 10)).pack(fill="x")
        self.refresh()
        self.window.wait_visibility()
        self.window.grab_set()
        self.register_button.focus_set()

    def refresh(self, selected=None):
        try:
            profiles = self.directory.profiles()
        except (OSError, sqlite3.Error) as error:
            self.status.set(f"Không đọc được hồ sơ. {error}")
            self.set_buttons()
            return False
        self.table.delete(*self.table.get_children())
        for profile in profiles:
            self.table.insert("", "end", iid=str(profile.id),
                              values=(profile.name, profile.sample_count, profile.id))
        if selected is not None and self.table.exists(str(selected)):
            self.table.selection_set(str(selected))
            self.table.see(str(selected))
        self.status.set(
            f"{len(profiles)} hồ sơ" if profiles
            else "Chưa có hồ sơ. Đăng ký người từ 1 đến 8 ảnh chân dung."
        )
        self.set_buttons()
        return True

    def set_buttons(self):
        ready = self.pending is None
        self.register_button.configure(state="normal" if ready else "disabled")
        for button in self.actions:
            button.configure(state="normal" if ready and self.table.selection() else "disabled")

    def selected(self):
        [profile_id] = self.table.selection()
        return int(profile_id), self.table.item(profile_id, "values")[0]

    def choose_photos(self):
        names = filedialog.askopenfilenames(
            parent=self.window, title=f"Chọn từ 1 đến {MAX_BATCH} ảnh của cùng một người",
            filetypes=IMAGE_TYPES,
        )
        if len(names) > MAX_BATCH:
            self.status.set(f"Chọn tối đa {MAX_BATCH} ảnh mỗi lần.")
            return []
        return [Path(name) for name in names]

    def save_photos(self, paths, **profile):
        photos = [(path.name, read_photo_path(path)) for path in paths]
        return self.directory.enroll(photos, **profile)

    def register(self):
        name = simpledialog.askstring("Đăng ký người", "Tên hiển thị", parent=self.window)
        if name is not None and (paths := self.choose_photos()):
            self.run(self.save_photos, paths, name=name)

    def add_photos(self):
        profile_id, _ = self.selected()
        if paths := self.choose_photos():
            self.run(self.save_photos, paths, profile_id=profile_id)

    def rename(self):
        profile_id, current = self.selected()
        name = simpledialog.askstring(
            "Đổi tên hồ sơ", "Tên hiển thị", initialvalue=current, parent=self.window
        )
        if name is not None:
            self.run(self.directory.rename, profile_id, name)

    def delete(self):
        profile_id, name = self.selected()
        if messagebox.askyesno("Xóa hồ sơ", f"Xóa hồ sơ {name} và toàn bộ mẫu khuôn mặt?",
                               parent=self.window):
            self.run(self.directory.delete, profile_id)

    def run(self, action, *args, **kwargs):
        self.pending = self.executor.submit(action, *args, **kwargs)
        self.status.set("Đang cập nhật hồ sơ…")
        self.set_buttons()
        self.window.after(50, self.finish)

    def finish(self):
        if not self.pending.done():
            self.window.after(50, self.finish)
            return
        future, self.pending = self.pending, None
        try:
            profile = future.result()
        except Exception as error:
            self.status.set(str(error))
            self.set_buttons()
            return
        if self.refresh(profile.id if profile else None):
            self.status.set(
                f"Đã lưu hồ sơ {profile.name} · {profile.sample_count} ảnh" if profile
                else "Đã xóa hồ sơ."
            )

    def close(self):
        if self.pending is None:
            self.window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Open the bundled portrait")
    args = parser.parse_args()
    window = tk.Tk()
    app = Matmoc(window)
    if args.demo:
        window.after(100, app.load_demo)
    window.mainloop()


if __name__ == "__main__":
    main()
