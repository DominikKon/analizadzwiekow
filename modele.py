from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MetadaneAudio:
    nazwa_pliku: str
    czestotliwosc_probkowania: int
    liczba_kanalow: int
    liczba_probek: int
    czas_trwania: float


@dataclass(frozen=True)
class WidmoFouriera:
    czestotliwosci: np.ndarray
    amplitudy: np.ndarray
    maks_czestotliwosc: float
    wymagane_probkowanie_nyquista: int


@dataclass(frozen=True)
class WektorCechWidmowych:
    liczba_ramek: int
    aktywne_ramki: int
    jasnosc_br: float
    nieregularnosc_ir: float
    tristimulus_1: float
    tristimulus_2: float
    tristimulus_3: float

    @property
    def wartosci(self) -> tuple[float, float, float, float, float]:
        return (
            self.jasnosc_br,
            self.nieregularnosc_ir,
            self.tristimulus_1,
            self.tristimulus_2,
            self.tristimulus_3,
        )


@dataclass(frozen=True)
class WynikAnalizy:
    metadane: MetadaneAudio
    docelowe_probkowanie: int
    czas_przed: np.ndarray
    sygnal_przed: np.ndarray
    widmo_przed: WidmoFouriera
    czas_po: np.ndarray
    sygnal_po: np.ndarray
    widmo_po: WidmoFouriera
    widmo_zapisu_hz: np.ndarray
    widmo_zapisu_amp: np.ndarray
    cechy: WektorCechWidmowych
