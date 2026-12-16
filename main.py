import tkinter as tk
from interfejs_graficzny import OknoAnalizatora


def uruchom_program() -> None:
    okno_glowne = tk.Tk()
    OknoAnalizatora(okno_glowne)
    okno_glowne.mainloop()


if __name__ == "__main__":
    uruchom_program()
