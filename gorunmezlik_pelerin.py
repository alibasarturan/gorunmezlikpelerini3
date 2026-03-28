"""
Görünmezlik Pelerini — Düzeltilmiş Versiyon
─────────────────────────────────────────────
Düzeltmeler:
  - HSV wrap-around (kırmızı tonlar) düzgün çalışıyor
  - Renk seçimi: birden fazla örnek alıp HSV aralığı öğreniyor
  - Maske kalitesi artırıldı (contour filtresi eklendi)
  - Tolerans canlı önizlemeli

Kontroller:
  SPACE  → Arka planı yeniden kaydet
  C      → Renk seçim modu (montuna tıkla — birden fazla nokta seç!)
  ENTER  → Renk seçimini onayla
  1 / 2  → Toleransı azalt / artır
  S      → Ekran görüntüsü kaydet
  R      → Renk seçimini sıfırla
  Q/ESC  → Çıkış
"""

import cv2
import numpy as np
import time


class InvisibilityCloak:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera açılamadı!")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.background = None
        self.color_picking = False

        # Renk aralığı — birden fazla örnek noktasından öğrenilir
        self.sampled_hsv = []        # Seçilen HSV örnekleri
        self.hsv_lower = None        # Hesaplanan alt sınır
        self.hsv_upper = None        # Hesaplanan üst sınır
        self.is_red_hue = False      # Kırmızı ton mu? (wrap-around gerekli)

        self.hsv_tolerance = np.array([12, 55, 55], dtype=np.int16)
        self.cloak_color_bgr = None
        self.erosion_iterations = 2  # Aşındırma (Erosion) miktarı

        self.window_name = "Gorunmezlik Pelerini"
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

    # ── Fare geri çağrısı ──────────────────────────────────────────────────
    def _mouse_callback(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or not self.color_picking:
            return

        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        h, w = frame.shape[:2]
        y1, y2 = max(0, y - 8), min(h, y + 9)
        x1, x2 = max(0, x - 8), min(w, x + 9)

        region_hsv = hsv[y1:y2, x1:x2].reshape(-1, 3).astype(np.int16)
        region_bgr = frame[y1:y2, x1:x2].reshape(-1, 3)

        mean_hsv = np.mean(region_hsv, axis=0)
        self.sampled_hsv.append(mean_hsv)

        if self.cloak_color_bgr is None:
            self.cloak_color_bgr = np.mean(region_bgr, axis=0).astype(int)

        self._compute_range()

        n = len(self.sampled_hsv)
        h_val = int(mean_hsv[0])
        print(f"[{n}. örnek] H={h_val}, S={int(mean_hsv[1])}, V={int(mean_hsv[2])}  "
              f"→ ENTER ile onayla veya daha fazla nokta seç")

    # ── HSV aralığını hesapla ──────────────────────────────────────────────
    def _compute_range(self):
        if not self.sampled_hsv:
            self.hsv_lower = self.hsv_upper = None
            return

        samples = np.array(self.sampled_hsv, dtype=np.float32)

        # Kırmızı hue wrap-around tespiti:
        # H değerleri 0-15 veya 165-180 arasındaysa kırmızı
        h_vals = samples[:, 0]
        low_red  = np.any(h_vals < 15)
        high_red = np.any(h_vals > 165)
        self.is_red_hue = low_red or high_red

        if self.is_red_hue:
            # 0-180 etrafında dönen H için: 180'den büyükleri negatife al
            h_adjusted = np.where(h_vals > 90, h_vals - 180, h_vals)
            samples_adj = samples.copy()
            samples_adj[:, 0] = h_adjusted
            mean_adj = np.mean(samples_adj, axis=0)
            std_adj  = np.std(samples_adj, axis=0) + 1
        else:
            mean_adj = np.mean(samples, axis=0)
            std_adj  = np.std(samples, axis=0) + 1

        tol = self.hsv_tolerance.astype(np.float32)
        # Standart sapma geniş renk dağılımını da kapsasın
        tol_h = max(tol[0], std_adj[0] * 2.5)
        tol_s = max(tol[1], std_adj[1] * 2.5)
        tol_v = max(tol[2], std_adj[2] * 2.5)

        if self.is_red_hue:
            h_center = float(mean_adj[0])  # negatif olabilir
            self.hsv_lower = np.array([h_center - tol_h, mean_adj[1] - tol_s, mean_adj[2] - tol_v])
            self.hsv_upper = np.array([h_center + tol_h, mean_adj[1] + tol_s, mean_adj[2] + tol_v])
        else:
            self.hsv_lower = mean_adj - np.array([tol_h, tol_s, tol_v])
            self.hsv_upper = mean_adj + np.array([tol_h, tol_s, tol_v])

    # ── Maske oluştur ──────────────────────────────────────────────────────
    def create_mask(self, frame):
        if self.hsv_lower is None:
            return np.zeros(frame.shape[:2], dtype=np.uint8)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if self.is_red_hue:
            # Kırmızı: iki aralık — düşük (0..upper) ve yüksek (lower..180)
            h_lo = float(self.hsv_lower[0])
            h_hi = float(self.hsv_upper[0])

            lower1 = np.array([max(0,   h_lo % 180), self.hsv_lower[1], self.hsv_lower[2]], dtype=np.uint8)
            upper1 = np.array([180,                  self.hsv_upper[1], self.hsv_upper[2]], dtype=np.uint8)
            lower2 = np.array([0,                    self.hsv_lower[1], self.hsv_lower[2]], dtype=np.uint8)
            upper2 = np.array([min(180, h_hi % 180), self.hsv_upper[1], self.hsv_upper[2]], dtype=np.uint8)

            # S ve V klip
            for arr in [lower1, lower2]:
                arr[1] = np.clip(arr[1], 0, 255)
                arr[2] = np.clip(arr[2], 0, 255)
            for arr in [upper1, upper2]:
                arr[1] = np.clip(arr[1], 0, 255)
                arr[2] = np.clip(arr[2], 0, 255)

            mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
        else:
            lower = np.clip(self.hsv_lower, [0, 0, 0],       [180, 255, 255]).astype(np.uint8)
            upper = np.clip(self.hsv_upper, [0, 0, 0],       [180, 255, 255]).astype(np.uint8)
            mask = cv2.inRange(hsv, lower, upper)

        # ── Morfoloji: gürültü temizle ──
        k_open   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_close  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open,  iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)

        # Küçük gürültü bölgelerini filtrele (contour alanı < 800 px²)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = np.zeros_like(mask)
        for cnt in contours:
            if cv2.contourArea(cnt) > 800:
                cv2.drawContours(filtered, [cnt], -1, 255, -1)
        mask = filtered

        # ── Aşındırma (Erosion) Metodu: gürültüyü net temizle ──
        if self.erosion_iterations > 0:
            mask = cv2.erode(mask, k_open, iterations=self.erosion_iterations)

        mask = cv2.dilate(mask, k_dilate, iterations=1)
        mask = cv2.GaussianBlur(mask, (9, 9), 0)

        return mask

    # ── Efekti uygula ─────────────────────────────────────────────────────
    def apply_cloak(self, frame):
        if self.background is None or self.hsv_lower is None:
            return frame

        mask = self.create_mask(frame)
        mask_f = mask.astype(np.float32) / 255.0
        mask_f = cv2.merge([mask_f, mask_f, mask_f])

        result = (self.background.astype(np.float32) * mask_f +
                  frame.astype(np.float32) * (1.0 - mask_f))
        return result.astype(np.uint8)

    # ── Arka plan kaydı ───────────────────────────────────────────────────
    def capture_background(self, num_frames=60):
        print("\n[!] ARKA PLAN KAYDEDİLİYOR — Kamera önünden çekilin!")
        for _ in range(30):          # Kamerayı ısıt
            self.cap.read()

        frames = []
        for i in range(num_frames):
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                frames.append(frame.astype(np.float32))

            display = frame.copy() if ret else np.zeros((480, 640, 3), np.uint8)
            remaining = 3 - int(i / (num_frames / 3))
            cv2.putText(display, f"Arka plan: {max(1, remaining)} sn",
                        (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(display, "KAMERA ONUNDEN CEKILIN!",
                        (100, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
            progress = int(640 * (i + 1) / num_frames)
            cv2.rectangle(display, (0, 460), (progress, 480), (0, 255, 0), -1)
            cv2.imshow(self.window_name, display)
            cv2.waitKey(1)

        self.background = np.median(frames, axis=0).astype(np.uint8)
        print("[✓] Arka plan kaydedildi!\n")

    # ── UI ────────────────────────────────────────────────────────────────
    def draw_ui(self, frame, fps):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 45), (20, 20, 30), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        cv2.putText(frame, "GORUNMEZLIK PELERINI", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (w - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Alt bilgi
        if self.color_picking:
            n = len(self.sampled_hsv)
            msg = f"RENK SEC ({n} ornek) | ENTER=onayla  R=temizle"
            cv2.putText(frame, msg, (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            # Artı işareti
            cx, cy = w // 2, h // 2
            cv2.line(frame, (cx - 15, cy), (cx + 15, cy), (0, 255, 255), 1)
            cv2.line(frame, (cx, cy - 15), (cx, cy + 15), (0, 255, 255), 1)
        elif self.hsv_lower is not None:
            color = tuple(int(c) for c in self.cloak_color_bgr) if self.cloak_color_bgr is not None else (128, 128, 128)
            cv2.rectangle(frame, (10, h - 38), (38, h - 10), color, -1)
            cv2.rectangle(frame, (10, h - 38), (38, h - 10), (255, 255, 255), 1)
            n = len(self.sampled_hsv)
            red_tag = " [KIRMIZI]" if self.is_red_hue else ""
            cv2.putText(frame, f"{n} ornek{red_tag} | Tol H:{self.hsv_tolerance[0]} S:{self.hsv_tolerance[1]} | Asindirma:{self.erosion_iterations}",
                        (48, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "[C] Renk sec  [SPACE] Arka plan  [1/2] Tolerans  [Q] Cikis",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # Arka plan durumu
        bg_ok = self.background is not None
        cv2.putText(frame, f"BG: {'OK' if bg_ok else 'YOK'}", (w - 85, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if bg_ok else (0, 0, 255), 1)

        return frame

    # ── Ana döngü ─────────────────────────────────────────────────────────
    def run(self):
        print("=" * 58)
        print("  GÖRÜNMEZLIK PELERİNİ  —  Düzeltilmiş Versiyon")
        print("=" * 58)
        print("  SPACE      → Arka planı yeniden kaydet")
        print("  C          → Renk seçim modu aç")
        print("               (montuna birden fazla nokta tıkla!)")
        print("  ENTER      → Renk seçimini onayla")
        print("  1 / 2      → Toleransı azalt / artır")
        print("  3 / 4      → Aşındırma (Erosion) miktarını azalt / artır")
        print("  R          → Renk seçimini sıfırla")
        print("  S          → Ekran görüntüsü kaydet")
        print("  Q / ESC    → Çıkış")
        print()

        self.capture_background()

        prev_time = time.time()
        fps = 0.0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            curr_time = time.time()
            fps = 0.9 * fps + 0.1 / max(curr_time - prev_time, 0.001)
            prev_time = curr_time

            result = frame.copy() if self.color_picking else self.apply_cloak(frame)
            result = self.draw_ui(result, fps)
            cv2.imshow(self.window_name, result)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord(' '):
                self.capture_background()
            elif key == ord('c'):
                self.color_picking = True
                self.sampled_hsv = []
                self.cloak_color_bgr = None
                self.hsv_lower = self.hsv_upper = None
                print("[!] RENK SEÇIM MODU — montunun farklı bölgelerine tıkla, ENTER ile onayla")
            elif key == 13:  # ENTER
                if self.sampled_hsv:
                    self.color_picking = False
                    self._compute_range()
                    print(f"[✓] Renk onaylandı! {len(self.sampled_hsv)} örnek | "
                          f"Kırmızı modu: {self.is_red_hue}")
                    print(f"    HSV alt: {np.clip(self.hsv_lower,[0,0,0],[180,255,255]).astype(int)}")
                    print(f"    HSV üst: {np.clip(self.hsv_upper,[0,0,0],[180,255,255]).astype(int)}")
                else:
                    print("[!] Henüz nokta seçilmedi.")
            elif key == ord('r'):
                self.sampled_hsv = []
                self.hsv_lower = self.hsv_upper = None
                self.cloak_color_bgr = None
                self.color_picking = False
                print("[!] Renk seçimi sıfırlandı")
            elif key == ord('s'):
                fname = f"gorunmezlik_{int(time.time())}.png"
                cv2.imwrite(fname, result)
                print(f"[✓] Kaydedildi: {fname}")
            elif key == ord('1'):
                self.hsv_tolerance[0] = max(3,  self.hsv_tolerance[0] - 2)
                self.hsv_tolerance[1] = max(20, self.hsv_tolerance[1] - 5)
                self.hsv_tolerance[2] = max(20, self.hsv_tolerance[2] - 5)
                if self.sampled_hsv:
                    self._compute_range()
                print(f"[−] Tol → H:{self.hsv_tolerance[0]} S:{self.hsv_tolerance[1]} V:{self.hsv_tolerance[2]}")
            elif key == ord('2'):
                self.hsv_tolerance[0] = min(35,  self.hsv_tolerance[0] + 2)
                self.hsv_tolerance[1] = min(130, self.hsv_tolerance[1] + 5)
                self.hsv_tolerance[2] = min(130, self.hsv_tolerance[2] + 5)
                if self.sampled_hsv:
                    self._compute_range()
                print(f"[+] Tol → H:{self.hsv_tolerance[0]} S:{self.hsv_tolerance[1]} V:{self.hsv_tolerance[2]}")
            elif key == ord('3'):  # 3 — aşındırma azalt
                self.erosion_iterations = max(0, self.erosion_iterations - 1)
                print(f"[∇] Aşındırma (Erosion): {self.erosion_iterations}")
            elif key == ord('4'):  # 4 — aşındırma artır
                self.erosion_iterations = min(10, self.erosion_iterations + 1)
                print(f"[Δ] Aşındırma (Erosion): {self.erosion_iterations}")

        self.cap.release()
        cv2.destroyAllWindows()
        print("\n[✓] Program kapatıldı.")


if __name__ == "__main__":
    cloak = InvisibilityCloak()
    cloak.run()