from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from analiza_fouriera import AnalizatorFouriera
from deskryptory_widmowe import EkstraktorCechWidmowych
from modele import MetadaneAudio, WidmoFouriera, WynikAnalizy
from probkowanie import PrzetwornikProbkowania
from wczytywanie_plikow import WczytywaczAudio
from zapis_wynikow import ZapisywaczWynikow


class OknoAnalizatora:

    KOLUMNY_CECH = {
        "ramki": "Liczba ramek (20 ms)",
        "br": "Średnia jasność (BR)",
        "ir": "Średnia nieregularność (IR)",
        "t1": "Średni Tristimulus 1 (T1)",
        "t2": "Średni Tristimulus 2 (T2)",
        "t3": "Średni Tristimulus 3 (T3)",
    }
    PASMA_ZAPISU_FFT = 100
    PUNKTY_WYKRESU = 2000

    def __init__(self, okno_glowne: tk.Tk) -> None:
        self.okno = okno_glowne
        self.okno.title("Analizator Dźwięku")
        self.okno.geometry("1160x840")
        self.okno.minsize(980, 680)

        self.sygnal: np.ndarray | None = None
        self.metadane: MetadaneAudio | None = None
        self.widmo_oryginalne: WidmoFouriera | None = None
        self.ostatni_wynik: WynikAnalizy | None = None

        self.zmienna_fs = tk.StringVar()
        self.zmienna_fs.trace_add("write", lambda *_: self._odswiez_status_nyquista())
        self.zmienna_wektora = tk.StringVar()

        self.etykieta_pliku: ttk.Label
        self.etykieta_nyquista: ttk.Label
        self.przycisk_zapisz: ttk.Button
        self.przycisk_analizuj: ttk.Button
        self.tabela_cech: ttk.Treeview
        self.figura: Figure
        self.plotno: FigureCanvasTkAgg
        self.os_czas_przed: Axes
        self.os_czas_po: Axes
        self.os_fft_przed: Axes
        self.os_fft_po: Axes

        self._zbuduj_interfejs()

    def _zbuduj_interfejs(self) -> None:
        panel_gorny = ttk.LabelFrame(self.okno, text="Sygnał wejściowy i parametry", padding=10)
        panel_gorny.pack(fill="x", padx=10, pady=(6, 4))

        wiersz_pliku = ttk.Frame(panel_gorny)
        wiersz_pliku.pack(fill="x", pady=2)

        ttk.Button(wiersz_pliku, text="Wczytaj plik", command=self._wczytaj_plik).pack(
            side="left", padx=4
        )
        self.etykieta_pliku = ttk.Label(wiersz_pliku)
        self.etykieta_pliku.pack(side="left", padx=10, fill="x", expand=True)
        ttk.Button(wiersz_pliku, text="Wyjdź", command=self._zamknij).pack(side="right", padx=4)

        wiersz_akcji = ttk.Frame(panel_gorny)
        wiersz_akcji.pack(fill="x", pady=6)

        self.przycisk_zapisz = ttk.Button(
            wiersz_akcji, text="Zapisz wyniki", command=self._zapisz_wyniki, state="disabled"
        )
        self.przycisk_zapisz.pack(side="left", padx=4)

        ttk.Label(wiersz_akcji, text="Częstotliwość próbkowania:").pack(side="left", padx=(20, 5))
        ttk.Entry(wiersz_akcji, textvariable=self.zmienna_fs, width=12).pack(side="left", padx=2)
        ttk.Label(wiersz_akcji, text="Hz").pack(side="left", padx=(2, 12))

        self.przycisk_analizuj = ttk.Button(
            wiersz_akcji, text="Analizuj", command=self._analizuj, state="disabled"
        )
        self.przycisk_analizuj.pack(side="left", padx=10)

        self.etykieta_nyquista = ttk.Label(panel_gorny)
        self.etykieta_nyquista.pack(anchor="w", padx=4, pady=(2, 0))

        panel_cech = ttk.LabelFrame(self.okno, text="Wektor cech dźwięku", padding=8)
        panel_cech.pack(fill="x", padx=10, pady=4)

        self.tabela_cech = ttk.Treeview(
            panel_cech, columns=tuple(self.KOLUMNY_CECH), show="headings", height=1
        )
        for klucz, naglowek in self.KOLUMNY_CECH.items():
            self.tabela_cech.heading(klucz, text=naglowek)
            self.tabela_cech.column(klucz, anchor="center", width=180, stretch=True)

        self.tabela_cech.insert("", "end", iid="wynik", values=("—",) * len(self.KOLUMNY_CECH))
        self.tabela_cech.pack(fill="x", padx=4, pady=(0, 4))

        wiersz_wektora = ttk.Frame(panel_cech)
        wiersz_wektora.pack(fill="x", padx=4)
        ttk.Label(
            wiersz_wektora,
            text="Wektor [Średnia jasność, Średnia nieregularność, Tristimulus 1, Tristimulus 2, Tristimulus 3]:",
        ).pack(side="left", padx=(0, 8))
        ttk.Entry(wiersz_wektora, textvariable=self.zmienna_wektora, state="readonly").pack(
            side="left", fill="x", expand=True
        )

        panel_wykresow = ttk.Frame(self.okno)
        panel_wykresow.pack(fill="both", expand=True, padx=10, pady=(4, 8))

        self.figura = Figure(figsize=(10, 5.2), dpi=100)
        siatka = self.figura.subplots(2, 2)
        self.os_czas_przed = siatka[0, 0]
        self.os_czas_po = siatka[0, 1]
        self.os_fft_przed = siatka[1, 0]
        self.os_fft_po = siatka[1, 1]
        self.figura.subplots_adjust(
            hspace=0.45, wspace=0.25, left=0.07, right=0.98, top=0.93, bottom=0.10
        )

        self.plotno = FigureCanvasTkAgg(self.figura, master=panel_wykresow)
        self.plotno.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.plotno, panel_wykresow).update()

        self._inicjalizuj_puste_osie()

    def _inicjalizuj_puste_osie(self) -> None:
        konfiguracja = (
            (self.os_czas_przed, "Przed próbkowaniem – Czas", "Czas [s]"),
            (self.os_czas_po, "Po próbkowaniu – Czas", "Czas [s]"),
            (self.os_fft_przed, "Przed próbkowaniem – Widmo FFT", "Częstotliwość [Hz]"),
            (self.os_fft_po, "Po próbkowaniu – Widmo FFT", "Częstotliwość [Hz]"),
        )
        for os_w, tytul, opis_x in konfiguracja:
            self._formatuj_os(os_w, tytul, opis_x)

    @staticmethod
    def _formatuj_os(os_w: Axes, tytul: str, opis_x: str, opis_y: str = "Amplituda") -> None:
        os_w.set_title(tytul, fontsize=9, fontweight="bold")
        os_w.set_xlabel(opis_x, fontsize=8)
        os_w.set_ylabel(opis_y, fontsize=8)
        os_w.grid(True, linestyle="--", alpha=0.5)

    def _pobierz_docelowe_fs(self) -> int | None:
        try:
            wartosc = int(self.zmienna_fs.get().strip())
            return wartosc if wartosc > 0 else None
        except ValueError:
            return None

    def _wczytaj_plik(self) -> None:
        sciezka = filedialog.askopenfilename(
            title="Wybierz plik dźwiękowy",
            filetypes=[
                ("Pliki WAV (*.wav)", "*.wav"),
                ("Pliki audio (*.wav, *.mp3, *.flac, *.ogg)", "*.wav *.mp3 *.flac *.ogg"),
                ("Pliki MP3 (*.mp3)", "*.mp3"),
            ],
        )
        if not sciezka:
            return

        try:
            self.sygnal, self.metadane = WczytywaczAudio.wczytaj_plik(sciezka)
            self.widmo_oryginalne = AnalizatorFouriera.analizuj_widmo(
                self.sygnal, self.metadane.czestotliwosc_probkowania
            )
            self.ostatni_wynik = None
            self.przycisk_zapisz.config(state="disabled")

            czas = self.metadane.czas_trwania
            fs_oryg = self.metadane.czestotliwosc_probkowania
            self.etykieta_pliku.config(
                text=(
                    f"{self.metadane.nazwa_pliku} | Próbkowanie: {fs_oryg} Hz | "
                    f"Czas: {int(czas // 60)}:{czas % 60:04.1f} | "
                    f"Próbek: {self.metadane.liczba_probek:,}"
                )
            )

            self.przycisk_analizuj.config(state="normal")
            self.zmienna_fs.set(str(fs_oryg))
            self._odswiez_status_nyquista()
        except (OSError, ValueError, RuntimeError) as blad:
            messagebox.showerror("Błąd wczytywania", f"Nie udało się wczytać pliku:\n{blad}")

    def _odswiez_status_nyquista(self) -> None:
        if self.widmo_oryginalne is None:
            return

        wymagane = self.widmo_oryginalne.wymagane_probkowanie_nyquista
        f_maks = self.widmo_oryginalne.maks_czestotliwosc
        docelowe_fs = self._pobierz_docelowe_fs()

        if docelowe_fs is None:
            self.etykieta_nyquista.config(
                text=f"✗ Kryterium Nyquista: podaj dodatnią liczbę całkowitą (min. {wymagane} Hz)",
                foreground="#cc0000",
            )
            return

        poprawne, _ = AnalizatorFouriera.sprawdz_kryterium_nyquista(
            docelowe_fs, self.widmo_oryginalne
        )
        ikona, stan, kolor = (
            ("✓", "spełnione", "#007700") if poprawne else ("✗", "niespełnione", "#cc0000")
        )
        self.etykieta_nyquista.config(
            text=(
                f"{ikona} Kryterium Nyquista {stan}: {docelowe_fs} Hz "
                f"(wymagane min. {wymagane} Hz dla f_max = {f_maks:.1f} Hz)"
            ),
            foreground=kolor,
        )

    def _analizuj(self) -> None:
        if self.sygnal is None or self.metadane is None or self.widmo_oryginalne is None:
            return

        docelowe_fs = self._pobierz_docelowe_fs()
        if docelowe_fs is None:
            messagebox.showerror(
                "Błąd", "Podaj dodatnią liczbę całkowitą dla częstotliwości próbkowania."
            )
            return

        poprawne, komunikat = AnalizatorFouriera.sprawdz_kryterium_nyquista(
            docelowe_fs, self.widmo_oryginalne
        )
        if not poprawne:
            messagebox.showerror("Kryterium Nyquista", komunikat)
            return

        try:
            fs_oryg = self.metadane.czestotliwosc_probkowania
            czas_przed = np.arange(len(self.sygnal)) / fs_oryg
            sygnal_po, czas_po = PrzetwornikProbkowania.zmien_probkowanie(
                self.sygnal, fs_oryg, docelowe_fs
            )
            widmo_po = AnalizatorFouriera.analizuj_widmo(sygnal_po, docelowe_fs)
            cechy = EkstraktorCechWidmowych.wyznacz_wektor_cech(sygnal_po, docelowe_fs)
            widmo_f_100, widmo_a_100 = PrzetwornikProbkowania.zredukuj_widmo(
                widmo_po.czestotliwosci, widmo_po.amplitudy, maks_punktow=self.PASMA_ZAPISU_FFT
            )

            self.ostatni_wynik = WynikAnalizy(
                metadane=self.metadane,
                docelowe_probkowanie=docelowe_fs,
                czas_przed=czas_przed,
                sygnal_przed=self.sygnal,
                widmo_przed=self.widmo_oryginalne,
                czas_po=czas_po,
                sygnal_po=sygnal_po,
                widmo_po=widmo_po,
                widmo_zapisu_hz=widmo_f_100,
                widmo_zapisu_amp=widmo_a_100,
                cechy=cechy,
            )

            wartosci_wektora = [f"{w:.4f}" for w in cechy.wartosci]
            opis_ramek = f"{cechy.liczba_ramek} (akt. {cechy.aktywne_ramki})"
            self.tabela_cech.item("wynik", values=[opis_ramek, *wartosci_wektora])
            self.zmienna_wektora.set(f"[{', '.join(wartosci_wektora)}]")
            self.przycisk_zapisz.config(state="normal")

            self._odswiez_wykresy(self.ostatni_wynik)
        except (ValueError, RuntimeError) as blad:
            messagebox.showerror("Błąd analizy", f"Wystąpił błąd podczas przetwarzania:\n{blad}")

    def _odswiez_wykresy(self, wynik: WynikAnalizy) -> None:
        serie = (
            (
                self.os_czas_przed,
                self.os_fft_przed,
                wynik.czas_przed,
                wynik.sygnal_przed,
                wynik.widmo_przed,
                wynik.metadane.czestotliwosc_probkowania,
                "#1f77b4",
                "Przed próbkowaniem",
            ),
            (
                self.os_czas_po,
                self.os_fft_po,
                wynik.czas_po,
                wynik.sygnal_po,
                wynik.widmo_po,
                wynik.docelowe_probkowanie,
                "#d62728",
                "Po próbkowaniu",
            ),
        )

        for os_t, os_f, czas, sygnal, widmo, fs, kolor, etykieta in serie:
            tx, sy = PrzetwornikProbkowania.zredukuj_przebieg(
                czas, sygnal, maks_punktow=self.PUNKTY_WYKRESU
            )
            os_t.clear()
            os_t.plot(tx, sy, color=kolor, linewidth=0.8)
            self._formatuj_os(os_t, f"{etykieta} – Czas ({fs} Hz)", "Czas [s]")

            fx, ay = PrzetwornikProbkowania.zredukuj_widmo(
                widmo.czestotliwosci, widmo.amplitudy, maks_punktow=self.PUNKTY_WYKRESU
            )
            nyquist = fs / 2.0
            os_f.clear()
            os_f.plot(fx, ay, color=kolor, linewidth=0.8, label="Widmo FFT")
            os_f.axvline(
                nyquist, color=kolor, linestyle="--", linewidth=1.1, label=f"Nyquist ({nyquist:.0f} Hz)"
            )
            os_f.set_xlim(0.0, nyquist)
            self._formatuj_os(
                os_f, f"{etykieta} – Widmo FFT (do {nyquist:.0f} Hz)", "Częstotliwość [Hz]"
            )
            os_f.legend(loc="upper right", fontsize=7)

        self.plotno.draw()

    def _zapisz_wyniki(self) -> None:
        if self.ostatni_wynik is None:
            return

        baza = Path(self.ostatni_wynik.metadane.nazwa_pliku).stem
        sciezka = filedialog.asksaveasfilename(
            title="Zapisz wyniki analizy",
            initialfile=f"{baza}_wyniki.csv",
            defaultextension=".csv",
            filetypes=[
                ("Arkusz CSV (*.csv)", "*.csv"),
                ("Plik tekstowy (*.txt)", "*.txt"),
                ("Plik JSON (*.json)", "*.json"),
            ],
        )
        if not sciezka:
            return

        try:
            ZapisywaczWynikow.zapisz_do_pliku(sciezka, self.ostatni_wynik)
            messagebox.showinfo("Zapisano", f"Wyniki zapisano w pliku:\n{sciezka}")
        except OSError as blad:
            messagebox.showerror("Błąd zapisu", f"Nie udało się zapisać pliku:\n{blad}")

    def _zamknij(self) -> None:
        if messagebox.askyesno("Wyjście", "Czy na pewno chcesz zamknąć program?"):
            self.okno.destroy()
