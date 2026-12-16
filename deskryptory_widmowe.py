from __future__ import annotations

import numpy as np
from scipy import signal

from modele import WektorCechWidmowych


class EkstraktorCechWidmowych:

    CZAS_RAMKI_MS = 20.0
    MNOZNIK_ROZDZIELCZOSCI_FFT = 4
    MIN_CZESTOTLIWOSC_TONU_HZ = 20.0
    MIN_ODSTEP_PIKOW_HZ = 30.0
    PROG_PIKU_F0 = 0.15
    TOLERANCJA_HARMONICZNEJ = 0.30
    LIMIT_HARMONICZNYCH = 30
    PROG_CISZY_WZGLEDNY = 0.01
    EPSILON = 1e-12

    @classmethod
    def utworz_macierz_widm(
        cls, sygnal: np.ndarray, fs: int, czas_ramki_ms: float = CZAS_RAMKI_MS
    ) -> tuple[np.ndarray, np.ndarray]:
        if sygnal.size == 0 or fs <= 0:
            return np.array([]), np.empty((0, 0))

        dlugosc_ramki = max(4, min(len(sygnal), int(round(czas_ramki_ms / 1000.0 * fs))))
        czestotliwosci, _, stft = signal.stft(
            sygnal,
            fs=fs,
            window="hamming",
            nperseg=dlugosc_ramki,
            noverlap=0,
            nfft=dlugosc_ramki * cls.MNOZNIK_ROZDZIELCZOSCI_FFT,
            boundary=None,
            padded=False,
        )
        macierz_widm = (np.abs(stft) * 2.0).T
        if macierz_widm.shape[1] > 0:
            macierz_widm[:, 0] *= 0.5
        return czestotliwosci, macierz_widm

    @classmethod
    def wyznacz_harmoniczne(
        cls,
        czestotliwosci: np.ndarray,
        widmo: np.ndarray,
        limit_harmonicznych: int = LIMIT_HARMONICZNYCH,
    ) -> np.ndarray:
        if len(widmo) < 3:
            return widmo.copy()

        maska_ac = czestotliwosci >= cls.MIN_CZESTOTLIWOSC_TONU_HZ
        if not np.any(maska_ac):
            maska_ac = czestotliwosci > 0.0
        widmo_ac = widmo[maska_ac]
        czest_ac = czestotliwosci[maska_ac]

        szczyt = float(np.max(widmo_ac))
        if szczyt <= 1e-9:
            return np.array([])

        krok_df = float(czestotliwosci[1] - czestotliwosci[0])
        min_odstep = max(1, int(round(cls.MIN_ODSTEP_PIKOW_HZ / krok_df))) if krok_df > 0 else 1
        piki, _ = signal.find_peaks(widmo_ac, height=cls.PROG_PIKU_F0 * szczyt, distance=min_odstep)
        indeks_f0 = int(piki[0]) if len(piki) else int(np.argmax(widmo_ac))

        f0 = max(float(czest_ac[indeks_f0]), krok_df)
        tolerancja = max(cls.TOLERANCJA_HARMONICZNEJ * f0, 2.0 * krok_df)

        wielokrotnosci = np.arange(1, limit_harmonicznych + 1) * f0
        cele = wielokrotnosci[wielokrotnosci <= czestotliwosci[-1]]

        harmoniczne: list[float] = []
        for cel in cele:
            pasmo = widmo[np.abs(czestotliwosci - cel) <= tolerancja]
            if pasmo.size:
                harmoniczne.append(float(np.max(pasmo)))
            else:
                harmoniczne.append(float(widmo[int(np.argmin(np.abs(czestotliwosci - cel)))]))

        return np.array(harmoniczne, dtype=np.float64)

    @classmethod
    def oblicz_br(cls, harmoniczne: np.ndarray) -> float:
        suma = float(np.sum(harmoniczne))
        if suma <= cls.EPSILON:
            return 0.0
        wagi = np.arange(1, len(harmoniczne) + 1, dtype=np.float64)
        return float(np.dot(wagi, harmoniczne) / suma)

    @staticmethod
    def oblicz_ir(harmoniczne: np.ndarray) -> float:
        if len(harmoniczne) < 3:
            return 0.0
        db = 20.0 * np.log10(np.maximum(harmoniczne, 1e-9))
        srednia_okna = (db[:-2] + db[1:-1] + db[2:]) / 3.0
        odchylenie = float(np.sum(np.abs(db[1:-1] - srednia_okna)))
        return float(np.log10(odchylenie)) if odchylenie > 1e-9 else 0.0

    @classmethod
    def oblicz_tristimulus(cls, harmoniczne: np.ndarray) -> tuple[float, float, float]:
        suma = float(np.sum(harmoniczne))
        if suma <= cls.EPSILON:
            return 0.0, 0.0, 0.0
        udzialy = harmoniczne / suma
        return (
            float(udzialy[0]),
            float(np.sum(udzialy[1:4])),
            float(np.sum(udzialy[4:])),
        )

    @classmethod
    def wyznacz_wektor_cech(cls, sygnal: np.ndarray, fs: int) -> WektorCechWidmowych:
        czestotliwosci, macierz_widm = cls.utworz_macierz_widm(sygnal, fs)
        prog_ciszy = (
            max(1e-7, float(np.max(macierz_widm)) * cls.PROG_CISZY_WZGLEDNY)
            if macierz_widm.size
            else 1e-7
        )

        wiersze: list[tuple[float, float, float, float, float]] = []
        for widmo in macierz_widm:
            if float(np.max(widmo)) <= prog_ciszy:
                continue
            harm = cls.wyznacz_harmoniczne(czestotliwosci, widmo)
            if harm.size == 0 or float(np.sum(harm)) <= cls.EPSILON:
                continue
            t1, t2, t3 = cls.oblicz_tristimulus(harm)
            wiersze.append((cls.oblicz_br(harm), cls.oblicz_ir(harm), t1, t2, t3))

        if wiersze:
            br, ir, sr_t1, sr_t2, sr_t3 = np.mean(
                np.array(wiersze, dtype=np.float64), axis=0
            ).tolist()
        else:
            br = ir = sr_t1 = sr_t2 = sr_t3 = 0.0

        return WektorCechWidmowych(
            liczba_ramek=int(macierz_widm.shape[0]),
            aktywne_ramki=len(wiersze),
            jasnosc_br=float(br),
            nieregularnosc_ir=float(ir),
            tristimulus_1=float(sr_t1),
            tristimulus_2=float(sr_t2),
            tristimulus_3=float(sr_t3),
        )
