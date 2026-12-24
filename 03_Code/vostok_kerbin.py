"""Сравнение двух вариантов расчёта с записью полёта команды на Кербине."""
import argparse
import csv
import json
import math
from pathlib import Path

from vostok_model import ROOT, PROFILES, G0, ENGINES, read_craft, simulate, apsides, save_csv
import numpy as np
import matplotlib.pyplot as plt


def telemetry(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(source)]
    if not all(math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError("В телеметрии есть некорректные числа.")
    if not all(b["time_s"] > a["time_s"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Проверьте время в телеметрии.")
    return [row for row in rows if row["mass_kg"] > 0]


def orbit_analysis(rows):
    # Для этого сценария ожидаются два разнесённых во времени разгона на орбите.
    # Разделяем группы по игровому времени, так как шаг записи может меняться.
    high = [r for r in rows if r["altitude_m"] > 150000]
    major = [i for i, r in enumerate(high) if r["thrust_n"] > 10000]
    times = [high[i]["time_s"] for i in major]
    gaps = [b-a for a,b in zip(times,times[1:])]
    if not gaps or max(gaps)<120 or major[0]==0:
        raise ValueError("Нет двух отдельных участков работы двигателя выше 150 км.")
    start = major[gaps.index(max(gaps))+1]
    stop = next((i for i in range(major[-1]+1,len(high)) if high[i]["thrust_n"]<1), None)
    if stop is None:
        raise ValueError("Нет измерения после выключения двигателя.")
    before = high[start-1]
    after = high[stop]
    if before["inertial_speed_m_s"] <= after["inertial_speed_m_s"]:
        raise ValueError("Последний манёвр не соответствует торможению.")
    result = []
    for name, row in [("До кругового разгона", high[major[0]-1]),
                      ("Перед торможением", before), ("После торможения", after)]:
        pe, ap = apsides(row["altitude_m"], row["vertical_speed_m_s"], row["inertial_speed_m_s"])
        result.append(dict(event=name, time_s=row["time_s"], altitude_m=row["altitude_m"],
                           pe_m=pe, ap_m=ap, speed_m_s=row["inertial_speed_m_s"],
                           mass_kg=row["mass_kg"]))
    return result


def compare(model, actual, common_end):
    """Равномерная сетка без растяжения времени. Крупные импульсы в модели дают скачки."""
    time = np.arange(0., math.floor(common_end)+1)
    pairs = [dict(time_s=t) for t in time]
    errors = {}
    for key in ("altitude_m", "inertial_speed_m_s", "vertical_speed_m_s", "surface_speed_m_s"):
        def interpolate(rows):
            return np.interp(time, [r["time_s"] for r in rows], [r[key] for r in rows])
        predicted = interpolate(model)
        measured = interpolate(actual)
        delta = predicted-measured
        errors[key] = dict(mae=float(np.mean(abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))))
        for row, left, right in zip(pairs, predicted, measured):
            row["model_"+key] = left
            row["ksp_"+key] = right
            row["delta_"+key] = left-right
    return pairs, errors


def overview(baseline, variant, actual, output):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.3), layout="constrained", sharex=True)
    for ax, key, label in zip(axes, ("altitude_m", "inertial_speed_m_s", "mass_kg"),
                               ("Высота, км", "Инерциальная скорость, км/с", "Масса, т")):
        for rows, name, color, style in [(actual, "KSP", "#0c726b", "-"),
                                          (baseline, "Базовый расчёт", "#b4451d", "--"),
                                          (variant, "Ранний наклон", "#4b55ad", ":")]:
            ax.plot([row["time_s"]/60 for row in rows], [row[key]/1000 for row in rows],
                    linewidth=2.1, linestyle=style, label=name, color=color)
        ax.set_title(label, fontsize=12, weight="bold", loc="left")
        ax.spines[["right","top"]].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="lower center", fontsize=9, ncol=3, frameon=False)
    axes[-1].set_xlabel("Время от старта, мин")
    axes[-1].set_xlim(left=0)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def maneuver_figure(rows, output, measures):
    left, right = measures[1]["time_s"]-8, measures[2]["time_s"]+8
    active = [r for r in rows if left <= r["time_s"] <= right]
    time = [r["time_s"] for r in active]
    pe = [apsides(r["altitude_m"], r["vertical_speed_m_s"], r["inertial_speed_m_s"])[0]
          /1000 for r in active]
    fig, ax = plt.subplots(figsize=(10.5, 3.55), layout="constrained")
    ax.plot(time, [r["altitude_m"]/1000 for r in active], color="#0c726b", lw=2.7,
            label="Текущая высота")
    ax.plot(time, pe, color="#b4451d", lw=2.4, label="Расчётный перицентр")
    ax.axhline(30, color="#536778", linestyle=":", lw=1.2)
    ax.text(time[0]+1, 34, "Цель 30 км", color="#455a6d")
    ax.set(xlabel="Время от старта, с",
           ylabel="Высота, км", xlim=(time[0],time[-1]), ylim=(0,222))
    ax.legend(loc="center right", frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=0.16)
    fig.savefig(output, dpi=185)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.25)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--flight", type=Path, help="запись KSP с таким же набором полей")
    parser.add_argument("--model-only", action="store_true", help="Расчёт без доступа к CSV команды")
    args = parser.parse_args()
    if args.flight and args.model_only:
        parser.error("Выберите либо --flight, либо --model-only")
    out = args.out or (args.flight.parent/"analysis" if args.flight else ROOT/"analysis")
    if args.flight and args.flight.resolve() != (ROOT.parent/"05_Telemetry"/"flight.csv").resolve() and out.resolve() == (ROOT/"analysis").resolve():
        parser.error("Для нового полёта выберите отдельную папку --out")
    craft = read_craft(ROOT.parent/"04_Rocket"/"Vostok.craft")
    main_path, main_events = simulate(craft, args.step, PROFILES["base"])
    turned, turned_events = simulate(craft, args.step, PROFILES["turn"])
    out.mkdir(exist_ok=True, parents=True)
    (out/"craft.json").write_text(json.dumps(craft, ensure_ascii=False, indent=2), encoding="utf-8")
    for tag, path, events in (("base", main_path, main_events), ("turn", turned, turned_events)):
        save_csv(out/f"model_{tag}.csv", path)
        save_csv(out/f"events_{tag}.csv", events)
        print(tag, "Время посадки, с", round(events[-1]["time_s"], 2))
    if args.model_only:
        return
    actual = telemetry(args.flight or ROOT.parent/"05_Telemetry"/"flight.csv")
    if not actual or actual[0]["time_s"] != 0 or actual[0]["altitude_m"]>500:
        raise ValueError("Нужна запись с момента старта с площадки.")
    measures = orbit_analysis(actual)
    save_csv(out/"orbits_ksp.csv", measures)
    mass_dv = G0*ENGINES["liquidEngine3.v2"][2]*math.log(measures[1]["mass_kg"]/measures[2]["mass_kg"])
    print("Оценка тормозного импульса по расходу массы, м/с", round(mass_dv, 3))
    for record in measures:
        print(record["event"], "Перицентр и апоцентр, км",
              round(record["pe_m"]/1000, 4), round(record["ap_m"]/1000, 4))
    common_end = min(main_path[-1]["time_s"], turned[-1]["time_s"], actual[-1]["time_s"])
    scores = {}
    for label, path in (("base", main_path), ("turn", turned)):
        pairs, scores[label] = compare(path, actual, common_end)
        scores[label]["last_time_s"] = pairs[-1]["time_s"]
        save_csv(out/f"comparison_{label}.csv", pairs)
    (out/"metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    overview(main_path, turned, actual, out/"comparison.png")
    maneuver_figure(actual, out/"maneuver.png", measures)


if __name__ == "__main__":
    main()
