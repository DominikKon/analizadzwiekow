from __future__ import annotations

from pathlib import Path
import numpy as np
import soundfile as sf

from modele import MetadaneAudio


class WczytywaczAudio:

    @staticmethod
    def wczytaj_plik(sciezka_pliku: str | Path) -> tuple[np.ndarray, MetadaneAudio]:
        sciezka = Path(sciezka_pliku)
        if not sciezka.is_file():
            raise FileNotFoundError(f"Plik nie istnieje: {sciezka}")

        dane, fs = sf.read(sciezka, dtype="float32", always_2d=True)
        if dane.size == 0:
            raise ValueError("Wybrany plik dźwiękowy nie zawiera próbek.")

        czestotliwosc = int(fs)
        sygnal = dane[:, 0] if dane.shape[1] == 1 else np.mean(dane, axis=1, dtype=np.float32)

        metadane = MetadaneAudio(
            nazwa_pliku=sciezka.name,
            czestotliwosc_probkowania=czestotliwosc,
            liczba_kanalow=int(dane.shape[1]),
            liczba_probek=int(len(sygnal)),
            czas_trwania=len(sygnal) / czestotliwosc if czestotliwosc > 0 else 0.0,
        )
        return sygnal, metadane
