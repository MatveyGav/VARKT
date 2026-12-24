"""Запись полёта в KSP 1 через kRPC. Без --launch управление не затрагивается."""
import argparse
import csv
from contextlib import ExitStack, suppress
from datetime import datetime
import inspect
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
FIELDS = ("time_s", "altitude_m", "surface_speed_m_s", "vertical_speed_m_s",
          "inertial_speed_m_s", "mass_kg", "thrust_n", "pitch_deg", "dynamic_pressure_pa")
SHIP = "R Vostok 1"


def check_csv(path):
    """Проверка формата без записи на диск. Никаких зависимостей от kRPC."""
    total = invalid = 0
    prev = None
    longest = 0.
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader, [])) != FIELDS:
            raise ValueError("Ожидаются столбцы " + ", ".join(FIELDS))
        for number, row in enumerate(reader, 2):
            total += 1
            try:
                vals = tuple(map(float, row))
                if len(vals) != len(FIELDS) or not all(map(math.isfinite, vals)):
                    raise ValueError("пропуск, лишнее поле или бесконечность")
                if vals[0] < 0 or (prev is not None and vals[0] <= prev):
                    raise ValueError("время отрицательно или не возрастает")
                if prev is not None:
                    longest = max(longest, vals[0] - prev)
                prev = vals[0]
                if vals[5] <= 0:
                    raise ValueError("масса меньше либо равна нулю")
            except ValueError as exc:
                invalid += 1
                if invalid <= 8:
                    print(f"Строка {number} — {exc}")
    if not total:
        raise ValueError("Нет данных")
    print(f"Строк {total}, замечаний {invalid}. Наибольший интервал {longest:.3f} с.")
    return total, invalid


def connect(port, stream_port):
    import krpc
    options = dict(name="Vostok telemetry", address="127.0.0.1")
    # В 0.5.4 используются два порта, в 0.8.0 один. Версии мода и клиента должны совпадать.
    if "rpc_port" in inspect.signature(krpc.connect).parameters:
        options.update(rpc_port=port, stream_port=stream_port)
    else:
        options.update(port=port, handshake_timeout=30)
    return krpc.connect(**options)


def fields(vessel):
    """Скорости в разных системах отсчёта. Тангаж берём в местной системе."""
    body = vessel.orbit.body
    ground = vessel.flight(body.reference_frame)
    inertial = vessel.flight(body.non_rotating_reference_frame)
    local = vessel.flight()
    return [(ground, "mean_altitude"), (ground, "speed"), (ground, "vertical_speed"),
            (inertial, "speed"), (vessel, "mass"), (vessel, "thrust"),
            (local, "pitch"), (ground, "dynamic_pressure")]


def launch_once(sc, vessel):
    """Только первая команда старта для исходной сборки. Других команд не будет."""
    if sc.active_vessel != vessel or vessel.name != SHIP:
        raise ValueError("Для старта выберите R Vostok 1")
    if vessel.situation != sc.VesselSituation.pre_launch:
        raise ValueError("Корабль уже не на старте")
    # В Vostok.craft двигатели и опоры имеют istg = 10.
    control = vessel.control
    if control.current_stage - 1 != 10 or vessel.thrust > 0:
        raise ValueError("Проверьте порядок ступеней. Следующей должна быть ступень 10")
    if not (0.95 <= control.throttle <= 1):
        raise ValueError("Перед --launch выставьте в игре полный газ")
    control.activate_next_stage()


def remove_stream(stream):
    with suppress(Exception):  # После потери соединения сервер уже недоступен.
        stream.remove()


def record(conn, output, hz=5., launch=False, mission=None):
    """Следим за активным аппаратом. При отделении переподключаем датчики."""
    if mission is not None and launch:
        raise ValueError("Нельзя запускать две программы старта одновременно")
    sc = conn.space_center
    states = sc.VesselSituation
    landed = (states.landed, states.splashed)
    start = previous = touchdown = None
    last_state = None
    count = skipped = 0
    next_message = 0.
    vessel = None
    output.parent.mkdir(exist_ok=True, parents=True)
    # Режим x защищает предыдущие полёты от перезаписи.
    with output.open("x", encoding="utf-8", newline="") as file, ExitStack() as sensors:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        file.flush()
        print("Файл записи", output)
        with ExitStack() as common:
            def subscribe(stack, obj, key):
                stream = conn.add_stream(getattr, obj, key)
                stack.callback(remove_stream, stream)
                stream()  # Запуск потока и ожидание первого значения.
                return stream

            current = subscribe(common, sc, "active_vessel")
            clock = subscribe(common, sc, "ut")
            if current() is None:
                raise RuntimeError("Откройте вид полёта и выберите аппарат")
            while True:
                active = current()
                if active is None:
                    raise RuntimeError("Игра потеряла активный аппарат. Предыдущие строки сохранены")
                if active != vessel:
                    sensors.close()
                    vessel = active
                    print("Отслеживается", vessel.name)
                    status = subscribe(sensors, vessel, "situation")
                    reads = [subscribe(sensors, obj, key) for obj, key in fields(vessel)]
                    touchdown = None
                    if mission is not None:
                        mission.on_ready(vessel)
                    elif launch:
                        launch_once(sc, vessel)
                        launch = False  # Никогда не повторяем команду при смене аппарата.
                        print("Отправлена одна команда старта")
                    elif start is None:
                        print("Ожидание старта или первого измерения в полёте")
                time.sleep(min(0.05, 0.5/hz))
                try:
                    state = status()
                    now = clock()
                    if not math.isfinite(now):
                        raise ValueError("Недопустимое игровое время")
                except Exception:
                    if current() != vessel:
                        continue
                    raise
                # Ошибку команды не повторяем при смене активного аппарата.
                if current() != vessel:
                    continue
                if mission is not None:
                    mission.update(vessel, now, state)
                try:
                    if start is None and state == states.pre_launch:
                        continue
                    if previous is not None:
                        if now < previous:
                            raise RuntimeError("Игровое время пошло назад. Начните новый журнал")
                        if now - previous < 1/hz - 1e-7:
                            continue  # Пауза или слишком близкие отсчёты.
                    values = [read() for read in reads]
                except Exception:
                    if current() != vessel:
                        continue
                    raise
                if current() != vessel:
                    continue
                if not all(map(math.isfinite, values)) or values[4] <= 0:
                    skipped += 1
                    continue
                if start is None:
                    start = now
                elapsed = now-start
                writer.writerow([round(elapsed, 6), *values])
                previous = now
                count += 1
                if count % 5 == 1:
                    file.flush()
                if elapsed >= next_message:
                    print(f"{elapsed:8.1f} с   {values[0]/1000:7.2f} км   {values[1]:7.1f} м/с")
                    next_message = elapsed + 10
                if state in landed:
                    if touchdown is None or state != last_state:
                        touchdown = elapsed
                        last_state = state
                    if elapsed - touchdown >= 3:
                        if mission is not None:
                            mission.confirm(vessel, now, state)
                        break
                else:
                    touchdown = None
    print(f"Посадка. Записано {count} строк, пропущено {skipped}.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", type=Path, help="проверить журнал без KSP")
    modes.add_argument("--probe", action="store_true", help="прочитать один отсчёт без записи")
    modes.add_argument("--launch", action="store_true", help="один раз активировать ступень 10")
    parser.add_argument("--output", type=Path, help="имя нового CSV")
    parser.add_argument("--hz", type=float, default=5, help="желаемая частота по игровому времени")
    parser.add_argument("--port", type=int, default=50000)
    parser.add_argument("--stream-port", type=int, default=50001)
    args = parser.parse_args()
    if args.check:
        _, invalid = check_csv(args.check)
        return 1 if invalid else 0
    if not 0.1 <= args.hz <= 50:
        parser.error("Допустимая частота от 0,1 до 50 Гц")
    output = args.output or ROOT/"logs"/datetime.now().strftime("flight_%Y%m%d_%H%M%S.csv")
    conn = connect(args.port, args.stream_port)
    try:
        if args.probe:
            v = conn.space_center.active_vessel
            if v is None:
                raise RuntimeError("Перейдите в режим полёта в KSP")
            print(v.name, v.situation, "Следующая ступень", v.control.current_stage - 1)
            for column, (obj, name) in zip(FIELDS[1:], fields(v)):
                print(column, getattr(obj, name))
        else:
            record(conn, output, args.hz, args.launch)
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nСбор данных остановлен. Уже записанные строки сохранены.")
    except ImportError as exc:
        raise SystemExit(f"Проверьте установку клиента kRPC для вашей версии мода. {exc}")
    except Exception as exc:
        raise SystemExit(f"Ошибка записи или проверки — {exc}")

