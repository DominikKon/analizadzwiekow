from __future__ import annotations

import numpy as np
from scipy.signal import windows

from modele import WidmoFouriera


class AnalizatorFouriera:

    PROG_ISTOTNOSCI_WIDMA = 0.02

    @classmethod
    def analizuj_widmo(cls, sygnal: np.ndarray, fs: int) -> WidmoFouriera:
        czestotliwosci, amplitudy = cls.oblicz_widmo_fft(sygnal, fs)
        maks_czest = cls.znajdz_maksymalna_czestotliwosc(czestotliwosci, amplitudy)
        wymagane_fs = max(1, int(np.ceil(2.0 * maks_czest)))
        return WidmoFouriera(
            czestotliwosci=czestotliwosci,
            amplitudy=amplitudy,
            maks_czestotliwosc=maks_czest,
            wymagane_probkowanie_nyquista=wymagane_fs,
        )

    @staticmethod
    def oblicz_widmo_fft(sygnal: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(sygnal)
        if n == 0 or fs <= 0:
            return np.array([]), np.array([])

        okno = windows.hamming(n)
        suma_okna = float(np.sum(okno))
        widmo = np.fft.rfft(sygnal * okno)
        czestotliwosci = np.fft.rfftfreq(n, d=1.0 / fs)
        amplitudy = np.abs(widmo) * (2.0 / suma_okna) if suma_okna > 0 else np.abs(widmo)

        if amplitudy.size > 0:
            amplitudy[0] *= 0.5
        if n % 2 == 0 and amplitudy.size > 1:
            amplitudy[-1] *= 0.5
        return czestotliwosci, amplitudy

    @classmethod
    def znajdz_maksymalna_czestotliwosc(
        cls,
        czestotliwosci: np.ndarray,
        amplitudy: np.ndarray,
        prog_wzgledny: float = PROG_ISTOTNOSCI_WIDMA,
    ) -> float:
        if amplitudy.size == 0 or float(np.max(amplitudy)) == 0.0:
            return 0.0
        istotne = np.flatnonzero(amplitudy >= float(np.max(amplitudy)) * prog_wzgledny)
        return float(czestotliwosci[istotne[-1]] if istotne.size else czestotliwosci[-1])

    @staticmethod
    def sprawdz_kryterium_nyquista(
        docelowe_fs: int, widmo_wejsciowe: WidmoFouriera
    ) -> tuple[bool, str]:
        wymagane_fs = widmo_wejsciowe.wymagane_probkowanie_nyquista
        if docelowe_fs < wymagane_fs:
            komunikat = (
                f"Zablokowano: {docelowe_fs} Hz łamie kryterium Nyquista.\n"
                f"Maksymalna składowa sygnału: {widmo_wejsciowe.maks_czestotliwosc:.1f} Hz.\n"
                f"Minimalne wymagane próbkowanie: {wymagane_fs} Hz."
            )
            return False, komunikat

        komunikat = f"Częstotliwość {docelowe_fs} Hz spełnia kryterium Nyquista (min. {wymagane_fs} Hz)."
        return True, komunikat
