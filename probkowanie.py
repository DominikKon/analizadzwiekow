from __future__ import annotations

import math
import numpy as np
from scipy import signal


class PrzetwornikProbkowania:

    LIMIT_WIELOFAZOWY = 2000
    DOMYSLNE_PASMA_WIDMA = 100
    DOMYSLNE_PUNKTY_PRZEBIEGU = 2000

    @classmethod
    def zmien_probkowanie(
        cls, sygnal: np.ndarray, stare_fs: int, nowe_fs: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if stare_fs <= 0 or nowe_fs <= 0:
            raise ValueError("Częstotliwość próbkowania musi być dodatnia.")

        if stare_fs == nowe_fs:
            nowy_sygnal = sygnal.copy()
        else:
            nwd = math.gcd(nowe_fs, stare_fs)
            gora, dol = nowe_fs // nwd, stare_fs // nwd
            if max(gora, dol) <= cls.LIMIT_WIELOFAZOWY:
                nowy_sygnal = signal.resample_poly(sygnal, gora, dol).astype(np.float32)
            else:
                liczba_probek = int(round(len(sygnal) * nowe_fs / stare_fs))
                nowy_sygnal = signal.resample(sygnal, liczba_probek).astype(np.float32)

        os_czasu = np.arange(len(nowy_sygnal)) / nowe_fs
        return nowy_sygnal, os_czasu

    @classmethod
    def zredukuj_widmo(
        cls,
        czestotliwosci: np.ndarray,
        amplitudy: np.ndarray,
        maks_punktow: int = DOMYSLNE_PASMA_WIDMA,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(czestotliwosci) <= maks_punktow or maks_punktow <= 0:
            return czestotliwosci, amplitudy

        przedzialy = np.array_split(np.arange(len(czestotliwosci)), maks_punktow)
        indeksy = [int(p[int(np.argmax(amplitudy[p]))]) for p in przedzialy if p.size > 0]
        return czestotliwosci[indeksy], amplitudy[indeksy]

    @classmethod
    def zredukuj_przebieg(
        cls,
        czas: np.ndarray,
        sygnal: np.ndarray,
        maks_punktow: int = DOMYSLNE_PUNKTY_PRZEBIEGU,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(czas) <= maks_punktow or maks_punktow < 2:
            return czas, sygnal

        przedzialy = np.array_split(np.arange(len(czas)), maks_punktow // 2)
        indeksy: list[int] = []
        for p in przedzialy:
            if p.size == 0:
                continue
            fragment = sygnal[p]
            i_min = int(p[int(np.argmin(fragment))])
            i_max = int(p[int(np.argmax(fragment))])
            indeksy.extend((i_min, i_max) if i_min <= i_max else (i_max, i_min))

        return czas[indeksy], sygnal[indeksy]
