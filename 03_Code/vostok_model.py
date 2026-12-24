"""Учебный расчёт полёта R Vostok 1 вокруг Кербина. СИ, плоское движение на восток."""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
R = 600_000.
MU = 3.5316e12
OMEGA = 2*math.pi/21549.425
G0 = 9.80665
TARGET_AP = 200_000.
TARGET_PE = 30_000.
AIR_TOP = 70_000.
# Начальные условия округлены по первой строке. Последующие измерения в расчёт не входят.
INITIAL_MASS = 288630.
SITE_ALTITUDE = 82.
# Оценки масс, площадей и программы управления. Прототип в .craft не задаёт их полностью.
DRY_SIDE = 11500.       # на один боковой блок
ORBITAL_STACK = 15000.  # после отделения центрального блока
RETURN_MASS = 1500.
DROP_ALTITUDE = 25000.
CD_AREA_START = 8.
CD_AREA_CORE = 3.
CD_AREA_RETURN = 6.
CD_AREA_CHUTES = 500.
COAST_FRACTION = 0.75
PITCH_TIMES = [0, 5, 20, 60, 100, 150, 210]
# Наклон к местному горизонту, в градусах. Основной сценарий совпадает с turn в общем отчёте.
PROFILES = {"turn": [90, 90, 60, 25, 3, 0, 0],
            "base": [90, 90, 75, 40, 18, 8, 0]}
PITCH_ANGLES = PROFILES["turn"]
# Тяга на уровне моря и в вакууме, вакуумный Isp, с.
ENGINES = {"liquidEngine": (205161., 240000., 310.),
           "radialLiquidEngine1-2": (108197., 120000., 305.),
           "liquidEngine3.v2": (14783., 60000., 345.)}


def read_craft(path):
    """Восстанавливаем дерево частей по связям link и суммируем топливо под каждым узлом."""
    text = path.read_text(encoding="utf-8-sig")
    parts = {}
    for block in text.split("\nPART\n{")[1:]:
        unique = re.search(r"\n\s*part = (\S+)", block).group(1)
        fuel = re.findall(r"\n\t\tname = (LiquidFuel|Oxidizer)\n\t\tamount = ([\d.]+)"
                          r"\n\t\tmaxAmount = [\d.]+\n\t\tflowState = (True|False)", block)
        parts[unique] = dict(name=unique.rsplit("_", 1)[0],
                             links=re.findall(r"\n\tlink = (\S+)", block),
                             fuel={k: float(amount) for k, amount, _ in fuel},
                             locked=sum(float(a) for _, a, state in fuel if state == "False"))

    def tree(uid):
        result = {uid}
        for child in parts[uid]["links"]:
            result.update(tree(child))
        return result

    def group(ids):
        names = Counter(parts[uid]["name"] for uid in ids)
        amounts = Counter()
        for uid in ids:
            amounts.update(parts[uid]["fuel"])
        locked = 5*sum(parts[uid]["locked"] for uid in ids)
        return dict(parts=len(ids), engines={k: names[k] for k in ENGINES if names[k]},
                    locked_kg=locked, available_kg=5*sum(amounts.values())-locked,
                    fuel_kg=5*sum(amounts.values()), liquid_units=amounts["LiquidFuel"],
                    oxidizer_units=amounts["Oxidizer"])

    boosters = [tree(uid) for uid in parts if parts[uid]["name"] == "radialDecoupler"]
    upper_candidates = [tree(uid) for uid in parts if parts[uid]["name"] == "Decoupler.1"]
    if not upper_candidates or len(boosters) != 4:
        raise ValueError("Не удалось выделить блоки. Нужна сборка R Vostok 1.")
    upper = max(upper_candidates, key=len)
    side = set().union(*boosters)
    core = set(parts)-side-upper
    parachutes = [float(h) for h in re.findall(r"\n\s*deployAltitude = ([\d.]+)", text)]
    if len(boosters) != 4 or len(set(parachutes)) != 1 or len(parachutes) != 4:
        raise ValueError("Ожидается исходная сборка R Vostok 1 с четырьмя блоками и парашютами.")
    return dict(name=text.splitlines()[0].split(" = ")[1], count=len(parts),
                boosters=len(boosters), parachutes=len(parachutes), opening_m=parachutes[0],
                side=group(side), core=group(core), upper=group(upper), total=group(parts))


def engine_group(group):
    sea = vacuum = flow = 0.
    for name, count in group["engines"].items():
        first, second, isp = ENGINES[name]
        sea += count*first
        vacuum += count*second
        flow += count*second/(isp*G0)
    return np.array([sea, vacuum, flow])


def apsides(h, vr, speed):
    """Высоты апсид оскулирующей орбиты, без дальнейшей тяги и атмосферы."""
    r = R+h
    if speed < abs(vr) or speed**2 >= 2*MU/r:
        raise ValueError("Проверьте скорость и условия эллиптической орбиты.")
    a = 1/(2/r-speed**2/MU)
    e = math.hypot(1-r/a, r*vr/math.sqrt(MU*a))
    return a*(1-e)-R, a*(1+e)-R


def controls(t, y, engines, area, angles):
    # Вектор состояния: радиус, угол, радиальная и касательная скорости, масса.
    r, phi, vr, vt, mass = y
    h = max(0., r-R)
    fraction = math.exp(-h/5600) if h < AIR_TOP else 0.
    sea, vacuum, flow = engines
    thrust = vacuum+(sea-vacuum)*fraction
    pitch = math.radians(np.interp(t, PITCH_TIMES, angles)) if thrust else 0.
    # Для сопротивления учитываем вращение атмосферы вместе с Кербином.
    u = vt-OMEGA*r
    k = 0.5*1.225*fraction*area*math.hypot(vr, u)
    ar = (thrust*math.sin(pitch)-k*vr)/mass-MU/r**2
    at = (thrust*math.cos(pitch)-k*u)/mass
    return np.array([vr, vt/r, vt*vt/r+ar, -vr*vt/r+at, -flow])


def rk4(t, y, dt, engines, area, angles):
    """Один шаг Рунге — Кутты. Берём четыре оценки производной за интервал dt."""
    k1 = controls(t, y, engines, area, angles)
    k2 = controls(t+dt/2, y+dt*k1/2, engines, area, angles)
    k3 = controls(t+dt/2, y+dt*k2/2, engines, area, angles)
    k4 = controls(t+dt, y+dt*k3, engines, area, angles)
    return y+dt*(k1+2*k2+2*k3+k4)/6


def record(t, y, phase):
    r, phi, vr, vt, mass = y
    return dict(time_s=t, phase=phase, altitude_m=r-R, vertical_speed_m_s=vr,
                inertial_speed_m_s=math.hypot(vr, vt), surface_speed_m_s=math.hypot(vr, vt-OMEGA*r),
                mass_kg=mass, angle_rad=phi)


def simulate(craft, step=0.25, angles=PITCH_ANGLES):
    """Полёт задан целями по высоте. Чтения flight.csv внутри симулятора нет."""
    if not 0 < step <= 1:
        raise ValueError("Допустимый шаг от 0 (исключая 0) до 1 с.")
    if min(craft[key]["available_kg"] for key in ("side", "core", "upper")) <= 0:
        raise ValueError("Проверьте запасы и подачу топлива в Vostok.craft.")
    side = engine_group(craft["side"])
    core = engine_group(craft["core"])
    # Заблокированная смесь остаётся на борту до сброса соответствующего блока.
    side_end = craft["side"]["available_kg"]/side[2]
    core_end = craft["core"]["available_kg"]/core[2]
    t = 0.
    y = np.array([R+SITE_ALTITUDE, 0., 0., OMEGA*(R+SITE_ALTITUDE), INITIAL_MASS])
    trajectory, events = [], []
    idle = (0., 0., 0.)

    def advance(label, stop, engines=idle, area=0., max_dt=1.):
        """Отрицательная функция события растёт до нуля. Последний шаг уточняем делением пополам."""
        nonlocal t, y
        start = t
        while stop(t, y) < 0:
            if t-start > 6000 or y[0] < R or y[-1] <= 0 or not np.isfinite(y).all():
                raise ValueError(f"Недостижимая граница этапа {label}")
            trajectory.append(record(t, y, label))
            dt = min(step, max_dt)
            new = rk4(t, y, dt, engines, area, angles)
            if stop(t+dt, new) >= 0:
                lo, hi = 0., dt
                for _ in range(32):
                    mid = (lo+hi)/2
                    if stop(t+mid, rk4(t, y, mid, engines, area, angles)) >= 0:
                        hi = mid
                    else:
                        lo = mid
                dt = hi
                new = rk4(t, y, dt, engines, area, angles)
            t, y = t+dt, new

    def event(label, dv=0.):
        data = record(t, y, label)
        pe, ap = apsides(data["altitude_m"], y[2], data["inertial_speed_m_s"])
        events.append(dict(**data, pe_m=pe, ap_m=ap, impulse_m_s=dv))

    def impulse(target_speed, label):
        # Орбитальные манёвры мгновенные. Расход массы по формуле Циолковского.
        dv = target_speed-y[3]
        y[3] = target_speed
        y[4] *= math.exp(-abs(dv)/(ENGINES["liquidEngine3.v2"][2]*G0))
        if ORBITAL_STACK-y[4] > craft["upper"]["available_kg"]-500:
            raise ValueError("Недостаточно запаса топлива орбитальной ступени.")
        event(label, dv)

    def cutoff(t, state):
        ap = apsides(state[0]-R, state[2], math.hypot(state[2], state[3]))[1]
        return max((ap-TARGET_AP)/1000, t-core_end)

    event("Старт")
    advance("Старт", lambda t, y: t-side_end, side+core, CD_AREA_START)
    y[4] -= craft["boosters"]*DRY_SIDE + craft["side"]["locked_kg"]
    event("Сброс боковых блоков")
    advance("Центральный блок", cutoff, core, CD_AREA_CORE)
    if t >= core_end-1e-6 or y[4] <= ORBITAL_STACK:
        raise ValueError("До выработки топлива требуемая высота не достигнута.")
    # Сброс центрального блока вместе с неиспользованным остатком смеси.
    y[4] = ORBITAL_STACK
    event("Отсечка и сброс блока")
    advance("Подъём без тяги", lambda t, y: -y[2], area=CD_AREA_CORE)
    if y[0]-R < AIR_TOP:
        raise ValueError("Верхняя точка находится в атмосфере.")
    event("До разгона")
    impulse(math.sqrt(MU/y[0]), "Круговая орбита")
    orbit_end = t+COAST_FRACTION*2*math.pi*math.sqrt(y[0]**3/MU)
    advance("Круговая орбита", lambda t, y: t-orbit_end)
    r = y[0]
    semi_axis = (r+R+TARGET_PE)/2
    impulse(math.sqrt(MU*(2/r-1/semi_axis)), "Торможение")
    advance("Снижение без тяги", lambda t, y: R+AIR_TOP-y[0])
    event("Вход в атмосферу")
    advance("Атмосфера", lambda t, y: R+DROP_ALTITUDE-y[0], area=CD_AREA_RETURN)
    y[4] = RETURN_MASS
    event("Отделение аппарата")
    advance("Спуск", lambda t, y: R+craft["opening_m"]-y[0], area=CD_AREA_RETURN)
    event("Парашюты")
    advance("Под парашютами", lambda t, y: R-y[0], area=CD_AREA_CHUTES, max_dt=0.025)
    y[0] = R
    event("Посадка")
    trajectory.append(record(t, y, "Посадка"))
    return trajectory, events


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_model(path, events, filename):
    """Только результаты симуляции. Масса показана крупнее в первые три минуты."""
    plt.rcParams.update({"font.size": 10, "text.color": "#17324d",
                         "axes.labelcolor": "#36536c", "axes.titlecolor": "#17324d",
                         "xtick.color": "#36536c", "ytick.color": "#36536c"})
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.6), layout="constrained")
    minutes = np.array([row["time_s"] for row in path])/60
    times = {row["phase"]: row["time_s"]/60 for row in events}

    def draw(ax, field, title, color, limit, markers):
        values = np.array([row[field] for row in path])/1000
        ax.plot(minutes, values, color=color, lw=2.3)
        ax.fill_between(minutes, values, color=color, alpha=0.07)
        ax.set_xlim(0, limit)
        maximum = max(values[minutes <= limit])
        ax.set_ylim(0, 1.28*maximum)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.set_xlabel("Время от старта, мин", loc="right", labelpad=0)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[:].set_visible(False)
        for event, label in markers:
            x = times[event]
            ax.axvline(x, color=color, alpha=0.6, linestyle="--", lw=1)
            ax.text(x + 0.012*limit, maximum*1.1, label, fontsize=9, color=color)

    full = math.ceil(minutes[-1])
    draw(axes[0], "altitude_m", "Высота над уровнем моря, км", "#00776e", full,
         [("Круговая орбита", "Выход на орбиту"), ("Торможение", "Торможение")])
    draw(axes[1], "inertial_speed_m_s", "Инерциальная скорость, км/с", "#3059a2",
         full, [("Вход в атмосферу", "Вход")])
    draw(axes[2], "mass_kg", "Масса при выведении, т", "#b04e1a", 3.5,
         [("Сброс боковых блоков", "Боковые блоки"), ("Отсечка и сброс блока", "Центральный")])
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="turn", help="программа наклона")
    parser.add_argument("--step", type=float, default=0.25, help="основной шаг в секундах")
    parser.add_argument("--out", type=Path, help="папка результатов")
    args = parser.parse_args()
    output = args.out or ROOT/"results"/args.profile
    craft = read_craft(ROOT.parent/"04_Rocket"/"Vostok.craft")
    path, events = simulate(craft, args.step, PROFILES[args.profile])
    output.mkdir(exist_ok=True, parents=True)
    save_csv(output/"model.csv", path)
    save_csv(output/"events.csv", events)
    params = dict(profile=args.profile, step_s=args.step, pitch_deg=PROFILES[args.profile],
                  time_s=PITCH_TIMES, initial_mass_kg=INITIAL_MASS, altitude_m=SITE_ALTITUDE,
                  target_ap_m=TARGET_AP, target_pe_m=TARGET_PE, craft=craft)
    (output/"inputs.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_model(path, events, output/"model.png")
    print("Сценарий", args.profile, "• время от старта и высота над уровнем моря")
    for e in events:
        print(f'{e["time_s"]:8.2f} с   {e["altitude_m"]/1000:7.2f} км    {e["phase"]}')
    print("Результаты сохранены в", output.resolve())


if __name__ == "__main__":
    main()
