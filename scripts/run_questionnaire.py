"""Dijital Anket ve Hatirlama Testi Uygulayicisi (AID 466).

Kullanim ornekleri:
  python scripts/run_questionnaire.py --participant P01 --stage pre
  python scripts/run_questionnaire.py --participant P01 --stage block1 --topic bees
  python scripts/run_questionnaire.py --participant P01 --stage block2 --topic volcanoes
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
MAT_DIR = ROOT / "experiment_materials"
DATA_DIR = ROOT / "data"


def load_json(name: str) -> dict:
    path = MAT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Materyal dosyasi bulunamadi: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class QuestionnaireApp:
    def __init__(self, participant: str, stage: str, topic: str | None, condition: str):
        self.participant = participant
        self.stage = stage
        self.topic = topic or ""
        self.condition = condition

        self.pre_post = load_json("pre_post_forms.json")
        self.ues = load_json("ues_sf.json")
        self.godspeed = load_json("godspeed.json")
        self.quizzes = load_json("quizzes.json")

        self.pages: list[dict] = []
        self.vars: dict[str, tk.Variable] = {}
        self._build_pages()
        self.page_idx = 0

        self.root = tk.Tk()
        self.root.title(f"AID 466 Deney Formu — Katılımcı: {participant} ({stage})")
        self.root.geometry("920x740")
        self.root.configure(bg="#0f172a")

        self._setup_styles()
        self._build_ui()
        self._render_page()

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background="#0f172a")
        style.configure("Card.TFrame", background="#1e293b")
        style.configure("Title.TLabel", background="#0f172a", foreground="#f8fafc",
                        font=("Segoe UI", 16, "bold"))
        style.configure("Sub.TLabel", background="#0f172a", foreground="#94a3b8",
                        font=("Segoe UI", 10))
        style.configure("Q.TLabel", background="#1e293b", foreground="#f1f5f9",
                        font=("Segoe UI", 11, "bold"), wraplength=820)
        style.configure("Hint.TLabel", background="#1e293b", foreground="#94a3b8",
                        font=("Segoe UI", 9))
        style.configure("TRadiobutton", background="#1e293b", foreground="#e2e8f0",
                        font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", "#334155")])

    def _build_pages(self) -> None:
        if self.stage == "pre":
            items = []
            for d in self.pre_post["demographics"]:
                items.append({"kind": "demo", **d})
            for tf in self.pre_post["topic_familiarity"]:
                items.append({
                    "kind": "familiarity",
                    "id": f"fam_{tf['topic_id']}",
                    "topic_id": tf["topic_id"],
                    "question": tf["question"],
                    "range": tf["range"],
                    "labels": tf["labels"],
                    "exclusion_threshold": tf.get("exclusion_threshold", 4),
                })
            self.pages.append({
                "title": "Bölüm 1 / 1: Katılımcı Ön Bilgi Formu",
                "subtitle": "Lütfen aşağıdaki soruları eksiksiz yanıtlayınız.",
                "items": items,
            })
        else:
            mc = self.pre_post["manipulation_check"]
            self.pages.append({
                "title": f"Bölüm 1 / 4: Genel Değerlendirme ({self.stage.upper()})",
                "subtitle": "Az önce dinlediğiniz anlatımı düşünerek yanıtlayınız.",
                "items": [{
                    "kind": "likert",
                    "id": mc["id"],
                    "question": mc["question"],
                    "range": mc["range"],
                    "labels": mc["labels"],
                }],
            })

            ues_items = []
            for it in self.ues["items"]:
                ues_items.append({
                    "kind": "likert",
                    "id": f"ues_{it['id']}",
                    "question": f"{it['id']}. {it['text']}",
                    "range": self.ues["scale_range"],
                    "labels": self.ues["scale_labels"],
                })
            self.pages.append({
                "title": "Bölüm 2 / 4: Etkileşim Deneyimi Ölçeği (UES-SF)",
                "subtitle": "1 = Kesinlikle katılmıyorum  |  2 = Katılmıyorum  |  3 = Kararsızım  |  4 = Katılıyorum  |  5 = Kesinlikle katılıyorum",
                "items": ues_items,
            })

            gs_items = []
            for sub_name, pairs in self.godspeed["subscales"].items():
                for p in pairs:
                    gs_items.append({
                        "kind": "semantic",
                        "id": f"gs_{p['id']}",
                        "left": p["left_anchor"],
                        "right": p["right_anchor"],
                        "range": self.godspeed["scale_range"],
                    })
            self.pages.append({
                "title": "Bölüm 3 / 4: Robot Değerlendirme Ölçeği (Godspeed)",
                "subtitle": self.godspeed["instruction"],
                "items": gs_items,
            })

            quiz_list = self.quizzes.get(self.topic)
            if not quiz_list:
                raise ValueError(f"Bilinmeyen veya eksik quiz konusu: {self.topic!r}")
            q_items = []
            for q in quiz_list:
                q_items.append({
                    "kind": "quiz",
                    "id": f"quiz_q{q['id']}",
                    "question": f"Soru {q['id']}: {q['question']}",
                    "options": q["options"],
                    "correct_index": q["correct_index"],
                })
            self.pages.append({
                "title": f"Bölüm 4 / 4: Hatırlama Testi ({len(q_items)} Soru)",
                "subtitle": "Anlatımda duyduğunuz bilgilere göre en doğru seçeneği işaretleyiniz.",
                "items": q_items,
            })

    def _build_ui(self) -> None:
        header = ttk.Frame(self.root, padding=(24, 16, 24, 8))
        header.pack(fill="x")
        self.title_lbl = ttk.Label(header, text="", style="Title.TLabel")
        self.title_lbl.pack(anchor="w")
        self.sub_lbl = ttk.Label(header, text="", style="Sub.TLabel")
        self.sub_lbl.pack(anchor="w", pady=(4, 0))

        container = ttk.Frame(self.root, padding=(24, 4, 24, 4))
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(container, bg="#0f172a", highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = ttk.Frame(self.canvas)

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas_win = self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self.canvas_win, width=e.width),
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        footer = ttk.Frame(self.root, padding=(24, 12, 24, 18))
        footer.pack(fill="x")
        self.prev_btn = tk.Button(
            footer, text="← Önceki Sayfa", command=self._prev_page,
            bg="#334155", fg="#f8fafc", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=16, pady=8, cursor="hand2"
        )
        self.prev_btn.pack(side="left")

        self.next_btn = tk.Button(
            footer, text="Sonraki Sayfa →", command=self._next_page,
            bg="#0284c7", fg="#ffffff", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=20, pady=8, cursor="hand2"
        )
        self.next_btn.pack(side="right")

    def _on_mousewheel(self, event) -> None:
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _render_page(self) -> None:
        for w in self.scroll_frame.winfo_children():
            w.destroy()
        self.canvas.yview_moveto(0.0)

        page = self.pages[self.page_idx]
        self.title_lbl.config(text=page["title"])
        self.sub_lbl.config(text=page["subtitle"])

        for item in page["items"]:
            card = ttk.Frame(self.scroll_frame, style="Card.TFrame", padding=(16, 12))
            card.pack(fill="x", pady=6)
            kind = item["kind"]

            if kind == "demo" and item["type"] == "number":
                ttk.Label(card, text=item["question"], style="Q.TLabel").pack(anchor="w")
                var = self.vars.setdefault(item["id"], tk.StringVar())
                ent = tk.Entry(card, textvariable=var, font=("Segoe UI", 11), width=14,
                               bg="#0f172a", fg="#f8fafc", insertbackground="#f8fafc")
                ent.pack(anchor="w", pady=(8, 0))

            elif kind == "demo" and item["type"] == "choice":
                ttk.Label(card, text=item["question"], style="Q.TLabel").pack(anchor="w")
                var = self.vars.setdefault(item["id"], tk.StringVar(value=""))
                row = ttk.Frame(card, style="Card.TFrame")
                row.pack(anchor="w", pady=(8, 0))
                for opt in item["options"]:
                    ttk.Radiobutton(row, text=opt, value=opt, variable=var).pack(side="left", padx=(0, 18))

            elif kind in ("likert", "familiarity") or (kind == "demo" and item["type"] == "likert"):
                ttk.Label(card, text=item["question"], style="Q.TLabel").pack(anchor="w")
                lo, hi = item["range"]
                labels = item.get("labels", {})
                if labels:
                    hint_txt = "   |   ".join(f"{k}: {v}" for k, v in labels.items())
                    ttk.Label(card, text=hint_txt, style="Hint.TLabel").pack(anchor="w", pady=(2, 6))
                var = self.vars.setdefault(item["id"], tk.IntVar(value=0))
                row = ttk.Frame(card, style="Card.TFrame")
                row.pack(anchor="w", pady=(4, 0))
                for val in range(lo, hi + 1):
                    ttk.Radiobutton(row, text=str(val), value=val, variable=var).pack(side="left", padx=(0, 20))

            elif kind == "semantic":
                lo, hi = item["range"]
                var = self.vars.setdefault(item["id"], tk.IntVar(value=0))
                row = ttk.Frame(card, style="Card.TFrame")
                row.pack(fill="x")
                lbl_l = ttk.Label(row, text=item["left"], style="Q.TLabel", width=22, anchor="e")
                lbl_l.pack(side="left", padx=(0, 14))
                for val in range(lo, hi + 1):
                    ttk.Radiobutton(row, text=str(val), value=val, variable=var).pack(side="left", padx=12)
                lbl_r = ttk.Label(row, text=item["right"], style="Q.TLabel", width=22, anchor="w")
                lbl_r.pack(side="left", padx=(14, 0))

            elif kind == "quiz":
                ttk.Label(card, text=item["question"], style="Q.TLabel").pack(anchor="w")
                var = self.vars.setdefault(item["id"], tk.IntVar(value=-1))
                for idx, opt in enumerate(item["options"]):
                    ttk.Radiobutton(
                        card, text=f"{chr(65 + idx)}) {opt}", value=idx, variable=var
                    ).pack(anchor="w", pady=(6, 0), padx=(12, 0))

        self.prev_btn.config(state="normal" if self.page_idx > 0 else "disabled")
        is_last = self.page_idx == len(self.pages) - 1
        self.next_btn.config(
            text="Kaydet ve Tamamla ✓" if is_last else "Sonraki Sayfa →",
            bg="#16a34a" if is_last else "#0284c7",
        )

    def _validate_current_page(self) -> bool:
        page = self.pages[self.page_idx]
        for item in page["items"]:
            var = self.vars[item["id"]]
            val = var.get()
            if item["kind"] == "demo" and item["type"] == "number":
                if not str(val).strip().isdigit():
                    messagebox.showwarning("Eksik Bilgi", f"Lütfen geçerli bir sayı giriniz:\n{item['question']}")
                    return False
            elif item["kind"] == "demo" and item["type"] == "choice":
                if not str(val).strip():
                    messagebox.showwarning("Eksik Bilgi", f"Lütfen bir seçenek işaretleyiniz:\n{item['question']}")
                    return False
            elif item["kind"] == "quiz":
                if int(val) < 0:
                    messagebox.showwarning("Eksik Cevap", f"Lütfen tüm soruları cevaplayınız:\n{item['question']}")
                    return False
            else:
                if int(val) <= 0:
                    messagebox.showwarning("Eksik Değerlendirme", "Lütfen sayfadaki tüm maddeleri puanlayınız.")
                    return False
        return True

    def _prev_page(self) -> None:
        if self.page_idx > 0:
            self.page_idx -= 1
            self._render_page()

    def _next_page(self) -> None:
        if not self._validate_current_page():
            return
        if self.page_idx < len(self.pages) - 1:
            self.page_idx += 1
            self._render_page()
        else:
            self._save_and_exit()

    def _save_and_exit(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / f"{self.participant}_forms.csv"

        if out_path.exists():
            with open(out_path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("stage") == self.stage:
                        messagebox.showerror(
                            "Kayıt Mevcut",
                            f"{self.participant} için '{self.stage}' aşaması zaten kaydedilmiş!\n"
                            f"Mevcut verinin üzerine yazılmadı: {out_path}",
                        )
                        return

        row: dict[str, object] = {
            "timestamp_unix": f"{time.time():.3f}",
            "participant_id": self.participant,
            "stage": self.stage,
            "topic": self.topic,
            "condition": self.condition,
        }

        warnings = []
        if self.stage == "pre":
            for d in self.pre_post["demographics"]:
                row[d["id"]] = str(self.vars[d["id"]].get()).strip()
            for tf in self.pre_post["topic_familiarity"]:
                key = f"fam_{tf['topic_id']}"
                score = int(self.vars[key].get())
                row[key] = score
                if score >= tf.get("exclusion_threshold", 4):
                    warnings.append(f"- '{tf['topic_id']}' konusu ön bilgi puanı: {score}/5 (dışlama eşiği >= 4)")
        else:
            mc_id = self.pre_post["manipulation_check"]["id"]
            row[mc_id] = int(self.vars[mc_id].get())

            sub_buckets: dict[str, list[float]] = {}
            all_ues: list[float] = []
            for it in self.ues["items"]:
                raw = int(self.vars[f"ues_{it['id']}"].get())
                scored = (6 - raw) if it["reverse_scored"] else raw
                row[f"ues_{it['id']}"] = scored
                sub_buckets.setdefault(it["subscale"], []).append(scored)
                all_ues.append(scored)
            for sub, vals in sub_buckets.items():
                row[f"ues_{sub}_mean"] = round(sum(vals) / len(vals), 3)
            row["ues_total_mean"] = round(sum(all_ues) / len(all_ues), 3)

            for sub_name, pairs in self.godspeed["subscales"].items():
                vals = []
                for p in pairs:
                    v = int(self.vars[f"gs_{p['id']}"].get())
                    row[f"gs_{p['id']}"] = v
                    vals.append(v)
                row[f"gs_{sub_name}_mean"] = round(sum(vals) / len(vals), 3)

            quiz_list = self.quizzes[self.topic]
            correct = 0
            for q in quiz_list:
                ans = int(self.vars[f"quiz_q{q['id']}"].get())
                is_ok = int(ans == q["correct_index"])
                row[f"quiz_q{q['id']}"] = ans
                row[f"quiz_q{q['id']}_correct"] = is_ok
                correct += is_ok
            row["quiz_score"] = correct
            row["quiz_total"] = len(quiz_list)
            row["quiz_pct"] = round(100.0 * correct / len(quiz_list), 1)

        existing_rows: list[dict] = []
        fieldnames: list[str] = list(row.keys())
        if out_path.exists():
            with open(out_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    for col in reader.fieldnames:
                        if col not in fieldnames:
                            fieldnames.insert(fieldnames.index("condition") + 1, col)
                existing_rows = list(reader)

        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in existing_rows:
                writer.writerow(r)
            writer.writerow(row)

        summary = f"Yanıtlar kaydedildi:\n{out_path}"
        if self.stage != "pre":
            summary += f"\n\nHatırlama Testi Skoru: {row['quiz_score']}/{row['quiz_total']} (%{row['quiz_pct']})"
        if warnings:
            summary += "\n\nDENEYCİ UYARISI:\n" + "\n".join(warnings)
        messagebox.showinfo("Tamamlandı", summary)
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    ap = argparse.ArgumentParser(description="AID 466 Dijital Anket ve Hatirlama Testi Uygulayicisi")
    ap.add_argument("--participant", required=True, help="Katilimci kodu (orn. P01)")
    ap.add_argument("--stage", required=True, choices=["pre", "block1", "block2"],
                    help="Oturum asamasi: pre, block1 veya block2")
    ap.add_argument("--topic", choices=["bees", "volcanoes"], default=None,
                    help="block1 ve block2 icin konu adi (bees veya volcanoes)")
    ap.add_argument("--condition", choices=["A", "B", "C", ""], default="",
                    help="Opsiyonel kosul etiketi (A veya B)")
    args = ap.parse_args()

    if args.stage in ("block1", "block2") and not args.topic:
        ap.error("--stage block1 veya block2 secildiginde --topic (bees veya volcanoes) zorunludur.")

    QuestionnaireApp(args.participant, args.stage, args.topic, args.condition).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())