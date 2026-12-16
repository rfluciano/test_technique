import math
from typing import Literal

Operation = Literal["add", "subtract", "multiply", "divide"]


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Le paramètre {name} doit être un nombre.")

    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"Le paramètre {name} est trop grand.") from error

    if not math.isfinite(number):
        raise ValueError(f"Le paramètre {name} doit être un nombre fini.")

    return number


def calculate(a: float, b: float, operation: Operation) -> float:
    """Effectue une opération arithmétique parmi les opérations autorisées."""

    first_number = _finite_number(a, "a")
    second_number = _finite_number(b, "b")

    if operation == "add":
        result = first_number + second_number
    elif operation == "subtract":
        result = first_number - second_number
    elif operation == "multiply":
        result = first_number * second_number
    elif operation == "divide":
        if second_number == 0:
            raise ZeroDivisionError("La division par zéro est impossible.")
        result = first_number / second_number
    else:
        raise ValueError("L'opération demandée n'est pas prise en charge.")

    if not math.isfinite(result):
        raise ValueError("Le résultat du calcul dépasse les limites autorisées.")

    return result
