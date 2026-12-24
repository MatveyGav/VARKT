"""Снимок состояния KSP 1 через kRPC 0.8.0. Только чтение, без смены корабля."""
import argparse
from datetime import datetime
from pathlib import Path


def read(query, default="?"):
    try:
        return query()
    except Exception:
        return default


def label(value):
    return str(value).split(".")[-1].lower()


def parts(vessel):
    names = {p.name.replace("_", ".") for p in vessel.parts.all}
    return " ".join(f"{key}={'да' if name in names else 'нет'}" for key, name in (
        ("AR202", "mumech.MJ2.AR202"), ("OCTO2", "probeCoreOcto2.v2"),
        ("кресло", "seatExternalCmd")))


def snapshot(sc, show_all=False):
    active = read(lambda: sc.active_vessel, None)
    lines = [f"Игровое время UT {read(lambda: sc.ut)}. Звёздочка означает активный объект."]
    count = 0
    vessels = list(sc.vessels)
    if active is not None and active not in vessels:
        vessels.append(active)
    for v in vessels:
        name = read(lambda: v.name)
        match = any(key in name.casefold() for key in ("vostok", "восток"))
        if not (show_all or match or v == active):
            continue
        count += int(match)
        state = label(read(lambda: v.situation))
        meaning = {"landed": "на поверхности", "splashed": "на воде",
                   "flying": "в атмосфере", "pre_launch": "на старте"}.get(state, "")
        lines.append(f"{'*' if v == active else '-'} {name} | {state} {meaning} | "
                     f"{label(read(lambda: v.type))} | {read(lambda: v.orbit.body.name)}")
        lines.append(f"  Экипаж {read(lambda: v.crew_count)} | масса {read(lambda: round(v.mass))} кг"
                     f" | {read(lambda: parts(v), 'состав недоступен')}")
        if v == active:
            lines.append("  " + read(lambda: motion(v), "высота и скорость недоступны"))
    if not count:
        lines.append("Восток по имени не найден. Исход неизвестен. Для полного списка есть --all.")
    lines.append("Сверьте объект с капсулой вашей попытки. Статус обломка не подтверждает посадку "
                 "капсулы. Состояние аппарата само по себе не доказывает сохранность экипажа.")
    return "\n".join(lines)


def motion(v):
    f = v.flight(v.orbit.body.reference_frame)
    return f"Над поверхностью {f.surface_altitude:.1f} м, вертикальная скорость {f.vertical_speed:.1f} м/с"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="показать все объекты")
    parser.add_argument("--port", type=int, default=50000)
    args = parser.parse_args()
    import krpc
    conn = krpc.connect(name="Vostok status", port=args.port, handshake_timeout=30)
    try:
        result = snapshot(conn.space_center, args.all)
    finally:
        conn.close()
    print(result)
    path = Path.cwd()/datetime.now().strftime("status_%Y%m%d_%H%M%S_%f.txt")
    with path.open("x", encoding="utf-8") as file:
        print(result, file=file)
    print("Сохранено", path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Снимок не завершён. Проверьте kRPC и режим полёта в KSP. {exc}")
