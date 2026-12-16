from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from modele import WynikAnalizy


class ZapisywaczWynikow:

    NAZWY_WEKTORA = (
        "Srednia_jasnosc_BR",
        "Srednia_nieregularnosc_IR",
        "Sredni_Tristimulus_1",
        "Sredni_Tristimulus_2",
        "Sredni_Tristimulus_3",
    )

    @classmethod
    def zapisz_do_pliku(cls, sciezka: str | Path, wynik: WynikAnalizy) -> None:
        plik_docelowy = Path(sciezka)
        rozszerzenie = plik_docelowy.suffix.lower().lstrip(".") or "csv"
        metody = {
            "json": cls._zapisz_json,
            "txt": cls._zapisz_txt,
            "csv": cls._zapisz_csv,
        }
        metody.get(rozszerzenie, cls._zapisz_csv)(plik_docelowy, wynik)

    @classmethod
    def _podsumowanie(cls, wynik: WynikAnalizy) -> list[tuple[str, Any]]:
        bazowe: list[tuple[str, Any]] = [
            ("Plik_zrodlowy", wynik.metadane.nazwa_pliku),
            ("Oryginalne_probkowanie_Hz", wynik.metadane.czestotliwosc_probkowania),
            ("Docelowe_probkowanie_Hz", wynik.docelowe_probkowanie),
            ("Maksymalna_czestotliwosc_Hz", round(wynik.widmo_przed.maks_czestotliwosc, 2)),
            ("Minimalne_probkowanie_Nyquista_Hz", wynik.widmo_przed.wymagane_probkowanie_nyquista),
            ("Liczba_ramek_20ms", wynik.cechy.liczba_ramek),
            ("Uwzglednione_ramki_aktywne", wynik.cechy.aktywne_ramki),
        ]
        cechy = [
            (nazwa, round(wartosc, 6))
            for nazwa, wartosc in zip(cls.NAZWY_WEKTORA, wynik.cechy.wartosci)
        ]
        return bazowe + cechy

    @classmethod
    def _zapisz_csv(cls, sciezka: Path, wynik: WynikAnalizy) -> None:
        with sciezka.open(mode="w", newline="", encoding="utf-8-sig") as plik:
            pisarz = csv.writer(plik, delimiter=";")
            pisarz.writerow(["Parametr", "Wartosc"])
            pisarz.writerows(cls._podsumowanie(wynik))
            pisarz.writerow([])
            pisarz.writerow(["Czestotliwosc_pasma_Hz", "Maks_amplituda_pasma_FFT"])
            for f_hz, amp in zip(wynik.widmo_zapisu_hz, wynik.widmo_zapisu_amp):
                pisarz.writerow([f"{float(f_hz):.2f}", f"{float(amp):.6f}"])

    @classmethod
    def _zapisz_txt(cls, sciezka: Path, wynik: WynikAnalizy) -> None:
        linie = [f"{klucz}: {wartosc}" for klucz, wartosc in cls._podsumowanie(wynik)]
        linie.append("")
        linie.append("Widmo FFT – szczyty w 100 pasmach [Hz -> Amplituda]:")
        for f_hz, amp in zip(wynik.widmo_zapisu_hz, wynik.widmo_zapisu_amp):
            linie.append(f"{float(f_hz):.2f}\t{float(amp):.6f}")
        sciezka.write_text("\n".join(linie) + "\n", encoding="utf-8")

    @classmethod
    def _zapisz_json(cls, sciezka: Path, wynik: WynikAnalizy) -> None:
        payload: dict[str, Any] = dict(cls._podsumowanie(wynik))
        payload["widmo_fft_100_pasm"] = [
            {"czestotliwosc_hz": round(float(f_hz), 2), "amplituda": round(float(amp), 6)}
            for f_hz, amp in zip(wynik.widmo_zapisu_hz, wynik.widmo_zapisu_amp)
        ]
        sciezka.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
