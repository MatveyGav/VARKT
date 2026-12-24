"""Игровая миссия R Vostok 1. KSP 1, Кербин, kRPC 0.8.0 и MechJeb 2.
Без --fly, --resume-orbit и --resume-descent скрипт только читает состояние игры. Для помощи на спуске добавьте --auto-return.
Флаги --fast (×10) и --fast50 (до ×50) ускоряют только ожидание торможения после выхода на круговую орбиту.
Флаг --trim-landing отделяет боковые узлы пустой капсулы на парашютном спуске.
Флаг --resume-orbit продолжает с круговой орбиты.
Флаг --resume-descent начинает с сохранения после торможения и до отделения капсулы.
https://krpc.github.io/krpc/0.8.0/python/api/mechjeb.html
"""
import argparse
import traceback
import csv
import math
from contextlib import suppress
from datetime import datetime
import telemetry
from check_landing import read, label

ORBIT = 200_000
PERI = 30_000
MAX_ORBIT_DELTA = 10_000
NODE_TOLERANCE = 1_000
STEP_DOWN = 420.0  # при переходе с ×50 на ×10
WARP_BUFFER = 180.0  # сколько игровых секунд оставить перед торможением


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


class Mission:
    def __init__(self, conn, auto_return=False, fast=False, early_chutes=False, fast50=False, trim_landing=False, resume_descent=False, resume_orbit=False):
        self.resume_orbit = resume_orbit
        self.early_chutes = early_chutes
        self.trim_landing = trim_landing
        self.resume_descent = resume_descent
        self.trim_index = 0
        self.landing_file = None
        self.watching = False
        self.next_report = 0
        self.last_status = None
        self.low_warning = False
        self.fast = fast or fast50
        self.fast50 = fast50
        self.warp_tried = False
        self.requested = 10
        self.stepping_down = False
        self.normal_since = None
        self.own_warp = False
        self.rate_seen = 1.
        self.auto_return = auto_return
        self.stage = None
        self.warned = False
        self.cut_retried = False
        self.coast_report = -1.
        self.event_file = None
        self.sc = conn.space_center
        self.mj = getattr(conn, "mech_jeb", None)
        self.phase = "ready"
        self.last = None
        self.start = None
        self.marker = None
        self.saved = []
        self.pending = None
        self.borrowed_node = False
        self.own_ascent = self.own_burn = False
        self.boosting = self.boosted = False
        self.history = []

    def note(self, now, label):
        t = round(now-self.start, 3)
        print(f"[{t:.1f} с] {label}", flush=True)
        self.history.append((t, label))
        if self.event_file is not None:
            csv.writer(self.event_file).writerow([t, label])
            self.event_file.flush()

    def preflight(self):
        if self.resume_descent or self.resume_orbit:
            return self.check_resume()
        if self.fast:
            require(self.sc.warp_rate == 1 and self.sc.physics_warp_factor == 0,
                    "Перед запуском установите скорость игры ×1.")
            _ = self.sc.rails_warp_factor, self.sc.can_rails_warp_at
        v = self.sc.active_vessel
        require(v is not None, "Откройте вид полёта в KSP.")
        require(v.name == telemetry.SHIP, "Нужна исходная сборка R Vostok 1.")
        require(v.situation == self.sc.VesselSituation.pre_launch, "Корабль уже не на старте.")
        require(abs(v.orbit.body.equatorial_radius-600000) < 1, "Нужен обычный Кербин.")
        c = v.control
        require(c.current_stage == 11 and not c.stage_lock and v.thrust == 0,
                "Следующей должна быть ступень 10, без блокировки и работающих двигателей.")
        require(len(v.parts.launch_clamps) == 4, "Ожидаются четыре стартовые опоры.")
        require(not c.nodes, "Есть чужие узлы манёвра. Скрипт не будет их менять.")
        require(self.mj is not None and self.mj.available and self.mj.ready,
                "Сервис MechJeb не готов. Проверьте kRPC 0.8.0 и мод MechJeb 2.")
        parts = v.parts.with_name("mumech.MJ2.AR202") or v.parts.with_name("mumech_MJ2_AR202")
        require(len(parts) == 1, "В сборке не найден единственный модуль AR202.")
        self.marker = parts[0]
        self.a = self.mj.ascent_guidance
        self.m = self.mj.maneuver_planner
        require(not self.a.enabled and not self.m.executing_node and not self.a.settings.staging.enabled,
                "Уже активен другой режим MechJeb. Проверьте управление.")
        require(self.a.launch_mode == self.mj.AscentLaunchMode.normal,
                "В MechJeb выбран отложенный старт.")
        # Читаем свойства заранее, чтобы выявить несовместимый интерфейс до старта.
        _ = (self.a.settings.staging.autostage_limit, self.a.settings.skip_circularization,
             self.m.operation_periapsis.time_selector.time_reference, self.m.rcs_only)
        _ = self.m.operation_circularize.time_selector.time_reference
        def single(items, stage, label):
            selected = [x for x in items if x.part.stage == stage]
            require(len(selected) == 1, f"Нужен один {label} на ступени {stage}.")
            return selected[0]
        self.terrier = single(v.parts.engines, 8, "двигатель")
        require(self.terrier.part.name.replace("_",".") == "liquidEngine3.v2", "Нужен Terrier на ступени 8.")
        single(v.parts.decouplers, 8, "разделитель")
        self.fairing = single(v.parts.fairings, 7, "обтекатель")
        if self.auto_return:
            self.prepare_descent(v)
        return v

    def prepare_descent(self, v):
        separators = [d for d in v.parts.decouplers if d.part.stage == 4]
        require(len(separators) == 1, "Нужен один разделитель капсулы на ступени 4.")
        self.separator = separators[0]
        self.chutes = [p for p in v.parts.parachutes if p.part.stage == 3]
        require(len(self.chutes) == 3, "Нужны три парашюта на ступени 3.")
        _ = self.sc.ParachuteSafeState.safe, self.sc.ParachuteState.deployed
        if not self.trim_landing:
            return
        # В предоставленном .craft за этими разделителями ровно эти детали.
        expected = (
            (2, "адаптер", ["adapterSmallMiniShort"]),
            (1, "пустое кресло", ["batteryPack", "parachuteRadial", "sasModule",
                                  "seatExternalCmd", "sepMotor1", "sepMotor1"]),
        )
        self.trim_steps = []
        for stage, name, names in expected:
            matches = [d for d in v.parts.decouplers if d.part.stage == stage]
            require(len(matches) == 1, f"Нужен один разделитель {stage} ({name}).")
            decoupler = matches[0]
            part = decoupler.part
            pending = list(part.children)
            branch = []
            while pending:
                item = pending.pop()
                branch.append(item)
                pending.extend(item.children)
            require(part.name.replace("_", ".") == "Decoupler.0"
                    and part.parent.name == "Mk1FuselageStructural"
                    and sorted(p.name for p in branch) == names,
                    f"Ветвь ступени {stage} отличается от Vostok.craft. Сверьте сборку.")
            self.trim_steps.append((stage, name, decoupler, branch))

    def check_resume(self):
        v = self.sc.active_vessel
        require(v is not None and v.name.startswith(telemetry.SHIP), "Выберите исходный R Vostok 1.")
        orbit = v.orbit
        require(orbit.body.name == "Kerbin" and abs(orbit.body.equatorial_radius-600000) < 1,
                "Нужен обычный Кербин.")
        states = self.sc.VesselSituation
        require(v.situation in (states.orbiting, states.sub_orbital, states.flying),
                "Выберите аппарат в полёте.")
        if self.resume_orbit:
            require(v.situation == states.orbiting and
                    190000 <= orbit.periapsis_altitude <= orbit.apoapsis_altitude <= 210000,
                    "Для продолжения с орбиты нужны Pe и Ap в пределах 190–210 км.")
            require(self.mj is not None and self.mj.available and self.mj.ready,
                    "Для орбитального торможения нужен готовый MechJeb.")
            if v.control.nodes:
                self.check_existing_node(v.control.nodes)
        else:
            require(abs(orbit.periapsis_altitude-PERI) <= NODE_TOLERANCE and not v.control.nodes,
                    "Нужно сохранение после торможения с Pe около 30 км и без узлов.")
        require(v.flight(orbit.body.reference_frame).mean_altitude > 25000 and
                7000 < v.mass < 21000 and v.control.current_stage in (7, 8),
                "Нужен орбитальный блок до отделения капсулы, выше 25 км.")
        require(self.sc.warp_rate == 1 and self.sc.physics_warp_factor == 0
                and self.sc.rails_warp_factor == 0
                and v.control.throttle < 0.01 and v.thrust < 100,
                "Перед продолжением проверьте ×1 и нулевой газ.")
        if self.mj is not None and self.mj.available and self.mj.ready:
            self.a = self.mj.ascent_guidance
            self.m = self.mj.maneuver_planner
            require(not self.a.enabled and not self.a.settings.staging.enabled
                    and not self.m.executing_node, "Отключите активные режимы MechJeb.")
        markers = v.parts.with_name("mumech.MJ2.AR202") or v.parts.with_name("mumech_MJ2_AR202")
        require(len(markers) == 1, "Не найден единственный модуль AR202.")
        self.marker = markers[0]
        self.verify_ship(v)
        if self.auto_return:
            self.prepare_descent(v)
        return v

    def check_existing_node(self, nodes):
        require(len(nodes) == 1, "Оставьте один узел торможения до Pe 30 км.")
        node = nodes[0]
        require(node.ut - self.sc.ut > 180 and abs(node.orbit.periapsis_altitude-PERI) <= NODE_TOLERANCE,
                "Существующий узел должен давать Pe около 30 км и быть дальше 180 с.")
        return node

    def change(self, obj, key, value):
        self.saved.append((obj, key, getattr(obj, key)))
        setattr(obj, key, value)

    def verify_ship(self, v):
        require(v == self.sc.active_vessel and self.marker.vessel == v,
                "Активный аппарат изменился. Возьмите управление в игре.")

    def on_ready(self, vessel):
        if self.phase == "manual" and not self.watching:
            return
        if self.phase != "ready":
            self.verify_ship(vessel)
            return
        require(self.preflight() == vessel, "Изменился корабль.")
        self.verify_ship(vessel)
        if self.resume_descent:
            self.start = self.sc.ut
            self.transition("return", self.start, "v4.8. Спуск из сохранения после торможения")
            return
        if self.resume_orbit:
            self.start = self.sc.ut
            self.note(self.start, f"v4.8. Продолжение с круговой орбиты. UT {self.start:.3f}")
            self.change(self.a.settings, "autowarp", False)
            nodes = vessel.control.nodes
            if nodes:
                self.pending = self.check_existing_node(nodes)
                self.borrowed_node = True
                self.node_ut = self.pending.ut
                self.note(self.start, "Используем существующий узел торможения")
                self.change(self.m, "rcs_only", False)
                self.begin_orbit_wait(vessel, self.start)
            else:
                self.note(self.start, "Новый узел через ¾ периода от текущего положения")
                self.plan(vessel, self.start)
            return
        settings = self.a.settings
        self.change(self.a, "ascent_type", self.mj.AscentType.classic)
        self.change(self.a, "desired_orbit_altitude", ORBIT)
        self.change(self.a, "desired_inclination", 0.)
        self.change(settings, "skip_circularization", True)
        self.change(settings, "autowarp", False)
        self.change(settings.staging, "autostage_limit", 8)
        self.change(settings, "autostage", True)
        require(settings.staging.autostage_limit == 8 and settings.skip_circularization and self.a.desired_orbit_altitude == ORBIT,
                "MechJeb не принял настройки.")
        self.start = self.sc.ut
        self.phase = "up"
        self.own_ascent = True
        self.note(self.start, f"Начало v4.8. Ступень {vessel.control.current_stage}. "
                  f"Помощь при спуске {self.auto_return}. Раннее раскрытие {self.early_chutes}. "
                  f"Отделение боковых узлов {self.trim_landing}. "
                  f"Предел на орбите ×{50 if self.fast50 else 10 if self.fast else 1}")
        self.a.enabled = True
        self.verify_ship(vessel)
        # Защита от второго старта, если опоры уже отпустил другой контроллер.
        if vessel.control.current_stage == 11 and vessel.situation == self.sc.VesselSituation.pre_launch:
            vessel.control.activate_next_stage()
        self.note(self.start, "MechJeb ведёт выведение на 200 км")

    def plan(self, v, now):
        orbit = v.orbit
        pe, ap = orbit.periapsis_altitude, orbit.apoapsis_altitude
        self.note(now, f"Орбита после разгона Pe {pe/1000:.3f} км, Ap {ap/1000:.3f} км")
        require(abs(pe-ORBIT) <= MAX_ORBIT_DELTA and abs(ap-ORBIT) <= MAX_ORBIT_DELTA,
                "Орбита за пределами 190–210 км. Автоматическое торможение отменено.")
        require(not v.control.nodes and not self.m.executing_node, "Есть незавершённый манёвр.")
        require(7 <= v.control.current_stage <= 8, "Проверьте орбитальную ступень.")
        delay = 0.75*orbit.period
        require(1200 < delay < 2300, "Неожиданный орбитальный период.")
        op = self.m.operation_periapsis
        timer = op.time_selector
        self.change(timer, "time_reference", self.mj.TimeReference.x_from_now)
        self.change(timer, "lead_time", delay)
        self.change(op, "new_periapsis", PERI)
        self.change(self.m, "rcs_only", False)
        self.verify_ship(v)
        nodes = op.make_nodes()
        require(len(nodes) == 1, "Проверьте созданные узлы манёвра в KSP.")
        self.pending = nodes[0]
        self.node_ut = self.pending.ut
        require(len(v.control.nodes) == 1 and abs(self.node_ut-now-delay) < 15,
                "Неожиданный узел или время манёвра.")
        require(abs(self.pending.orbit.periapsis_altitude-PERI) <= NODE_TOLERANCE,
                "Узел не даёт ожидаемый перицентр.")
        self.begin_orbit_wait(v, now)

    def begin_orbit_wait(self, v, now):
        self.verify_ship(v)
        if self.fast or self.resume_orbit:
            remaining = self.node_ut - self.sc.ut
            self.transition("orbit_wait", now, f"Узел торможения через {remaining:.1f} с. Ожидание на орбите")
            return
        self.execute_brake(v, now)

    def execute_brake(self, v, now):
        self.verify_ship(v)
        if self.sc.warp_rate != 1 or self.sc.rails_warp_factor or self.sc.physics_warp_factor:
            self.own_warp = True
            self.normal_since = None
            self.stop_warp()
            self.transition("normalize", now, "Ждём устойчивую скорость ×1 перед торможением")
            return
        self.own_burn = True
        self.m.execute_next_node()
        self.phase, self.since = "burn", now
        self.note(now, f"До расчётного манёвра {self.node_ut-now:.1f} с. Цель Pe 30 км")

    def stop_warp(self):
        if self.own_warp:
            self.sc.rails_warp_factor = 0

    def orbit_wait(self, v, now):
        # Не блокируем запись телеметрии. Манёвр передаём MechJeb только на ×1.
        sc, c, orbit = self.sc, v.control, v.orbit
        remaining = self.node_ut - max(now, sc.ut)
        rate = sc.warp_rate
        if sc.physics_warp_factor:
            sc.physics_warp_factor = 0
            self.normal_since = None
            self.transition("normalize", now, "Сброс физического ускорения. Ждём ×1")
            return
        if self.phase == "orbit_wait" and (sc.rails_warp_factor > 0 or rate > 1):
            self.own_warp = True
            self.warp_tried = True
            self.stepping_down = False
            self.normal_since = None
            self.requested = 50 if self.fast50 and remaining > STEP_DOWN else 10
            self.transition("fast", now, f"Ручное орбитальное ускорение. До узла {remaining:.1f} с")
        if self.phase == "fast" and remaining <= WARP_BUFFER:
            self.stop_warp()
            self.transition("normalize", now, "Отключаем ускорение перед манёвром")
            return
        require(remaining > 90, "До узла осталось мало времени. Проверьте манёвр вручную.")
        nodes = c.nodes
        require(len(nodes) == 1 and nodes[0] == self.pending and
                abs(self.pending.ut-self.node_ut) < 1 and not self.m.executing_node,
                "Узел торможения изменился или другой автопилот начал манёвр.")
        require(190000 <= orbit.periapsis_altitude <= orbit.apoapsis_altitude <= 210000
                and c.current_stage in (7,8) and not self.a.enabled,
                "Изменились орбита, ступень или режим выведения.")
        if self.phase == "normalize":
            # При сбросе с ×50 во время плавного замедления проходят игровые секунды.
            if rate != 1 or sc.rails_warp_factor != 0:
                self.normal_since = None
                self.stop_warp()
                require(now-self.since < (80 if self.fast50 else 30),
                        "Игра не подтвердила возврат к ×1.")
                return
            if self.normal_since is None:
                self.normal_since = now
            if now-self.normal_since < 3:
                return
            self.own_warp = False
            if remaining > WARP_BUFFER:
                self.transition("orbit_wait", now, "Скорость ×1. Можно включить обычное ускорение вручную")
                return
            self.note(now, f"Подтверждена скорость ×1. До узла {remaining:.1f} с")
        if self.phase == "fast":
            if rate != self.rate_seen:
                self.note(now, f"Скорость игры ×{rate:g}")
                self.rate_seen = rate
            if v.thrust >= 100 or c.throttle >= 0.01:
                self.stop_warp()
                raise RuntimeError("Обнаружена тяга или включён газ. Проверьте управление.")
            # При переходе вниз игра может показывать промежуточный темп.
            if self.stepping_down and rate <= 10.01:
                self.stepping_down = False
            if self.fast50 and remaining > STEP_DOWN and 10.01 < rate <= 50.01:
                self.requested = 50
            ceiling = 50 if self.stepping_down else self.requested
            if rate > ceiling + 0.01 or (rate == 1 and now-self.since >= 5):
                self.stop_warp()
                self.transition("normalize", now, "Ускорение прервано. Возвращаемся к ×1")
                return
            if self.requested == 50 and remaining <= STEP_DOWN:
                if rate <= 10.01 or not sc.can_rails_warp_at(2):
                    self.stop_warp()
                    self.transition("normalize", now, "Переходим к ×1 без промежуточного ускорения")
                    return
                self.verify_ship(v)
                sc.rails_warp_factor = 2
                self.requested = 10
                self.stepping_down = True
                self.note(now, f"Запрос снижения до ×10. До узла {remaining:.1f} с")
            return
        if rate != 1:
            return
        if self.phase == "orbit_wait" and now-self.since < 5:
            return
        if not (v.thrust < 100 and c.throttle < 0.01):
            require(now-self.since < 20, "Перед манёвром не подтверждено отключение тяги.")
            return
        if self.fast and self.phase == "orbit_wait" and not self.warp_tried and remaining > WARP_BUFFER + 60:
            self.warp_tried = True
            # В обычном KSP индексы 3 и 2 запрашивают ×50 и ×10 соответственно.
            options = [(2, 10)]
            if self.fast50 and remaining > STEP_DOWN + 120:
                options.insert(0, (3, 50))
            for factor, target in options:
                if not sc.can_rails_warp_at(factor):
                    continue
                self.verify_ship(v)
                self.own_warp = True
                self.requested = target
                sc.rails_warp_factor = factor
                self.transition("fast", now, f"Запрос ×{target} на орбите. До узла {remaining:.1f} с")
                return
            self.note(now, "KSP не разрешила автоускорение. Ожидаем на ×1. "
                           "Допустимо обычное ручное ускорение на этом участке.")
        if self.phase == "orbit_wait" and remaining > WARP_BUFFER:
            return
        require(abs(self.pending.orbit.periapsis_altitude-PERI) <= NODE_TOLERANCE,
                "Изменился прогноз перицентра узла.")
        if sc.warp_rate != 1 or sc.rails_warp_factor != 0 or sc.physics_warp_factor:
            self.own_warp = True
            self.normal_since = None
            self.stop_warp()
            self.transition("normalize", now, "Перед узлом возвращаемся к ×1")
            return
        require(self.node_ut-sc.ut > 90, "До узла осталось менее 90 с. Проверьте манёвр вручную.")
        self.execute_brake(v, now)

    def transition(self, name, now, label):
        self.phase, self.since = name, now
        self.note(now, label)

    def readings(self, v):
        flight = v.flight(v.orbit.body.reference_frame)
        c = v.control
        return (f"h={flight.mean_altitude/1000:.2f} км, Ap={v.orbit.apoapsis_altitude/1000:.2f} км, "
                f"vr={flight.vertical_speed:.1f} м/с, ступень={c.current_stage}, "
                f"газ={c.throttle:.4f}, тяга={v.thrust:.1f} Н, масса={v.mass:.0f} кг, "
                f"выведение={self.a.enabled}, автоступени={self.a.settings.staging.enabled}, "
                f"узлов={len(c.nodes)}, манёвр={self.m.executing_node}")

    def begin_coast(self, v, now):
        # Сначала определяем положение корабля независимо от состояния газа.
        f = v.flight(v.orbit.body.reference_frame)
        if f.vertical_speed < -5:
            raise RuntimeError("Началось снижение до кругового разгона. " + self.readings(v))
        if f.mean_altitude < 70500:
            return
        c = v.control
        ap = v.orbit.apoapsis_altitude
        self.note(now, "До передачи управления. " + self.readings(v))
        # Ap ниже цели не авария: атмосфера уже позади, недобор можно добрать тягой.
        require(150000 <= ap <= 210000 and f.vertical_speed > 0,
                "Нужны подъём и прогноз Ap 150–210 км. " + self.readings(v))
        require(c.current_stage in (7, 8, 9) and not c.nodes and not self.m.executing_node,
                "Проверьте ступень и узлы перед отключением выведения. " + self.readings(v))
        self.verify_ship(v)
        self.a.enabled = False
        self.a.settings.autostage = False
        if self.a.settings.staging.enabled:
            self.a.settings.staging.enabled = False
        c.throttle = 0.
        # Показания газа и тяги проверяются на следующих тиках, до отделения.
        self.transition("coast", now, "Команда убрать газ. Ожидание подтверждения от KSP")

    def boost(self, v, now):
        c = v.control
        ap = v.orbit.apoapsis_altitude
        require(not c.nodes and not self.m.executing_node and not self.a.enabled
                and c.current_stage in (7, 8),
                "Во время доразгона изменилось управление. " + self.readings(v))
        require(now-self.since < 120 and v.orbit.time_to_apoapsis > 60
                and v.flight(v.orbit.body.reference_frame).vertical_speed > 0,
                "Доразгон не завершён. " + self.readings(v))
        if ap >= ORBIT - 500:
            c.throttle = 0.
            self.stop_boost(v)
            self.transition("check", now, f"Доразгон окончен, Ap {ap/1000:.2f} км")
            return
        # Косинус угла между носом корабля и вектором скорости.
        if v.direction(v.orbital_reference_frame)[1] < math.cos(math.radians(5)):
            c.throttle = 0.
            self.burn_since = None
            return
        if self.burn_since is None:
            self.burn_since = now
        c.throttle = max(0.1, min(1.0, (ORBIT-ap)/8000))
        # Тяге даём 5 с на появление после подачи газа.
        require(now-self.burn_since < 5 or v.thrust > 0,
                "Нет тяги Terrier при доразгоне. " + self.readings(v))

    def stop_boost(self, v):
        v.auto_pilot.engaged = False
        self.boosting = False

    def advance_stage(self, v, now, target):
        self.verify_ship(v)
        c = v.control
        require(not self.a.enabled and not self.a.settings.staging.enabled,
                "Другой контроллер ещё управляет ступенями.")
        require(not c.stage_lock and c.current_stage == target+1 and not c.nodes,
                "Изменился порядок ступеней или появились узлы.")
        require(c.throttle < 0.01 and v.thrust < 100 and target in (8, 7),
                "Перед отделением проверьте газ и тягу.")
        self.note(now, f"Команда ступени {target}, масса до команды {v.mass:.0f} кг")
        c.activate_next_stage()

    def prepare(self, v, now):
        c = v.control
        dt = now-self.since
        if dt < 2:
            return
        if dt >= 20:
            reason = {"coast": "Нет подтверждения отключения выведения, газа или тяги.",
                      "upper": "Не подтверждено отделение центрального блока.",
                      "check": "Проверьте обтекатель 7 и доступную тягу Terrier."}
            raise RuntimeError(reason[self.phase] + " " + self.readings(v))
        if self.phase == "coast":
            require(not c.nodes and not self.m.executing_node,
                    "Обнаружен сторонний узел при передаче управления.")
            if self.a.enabled or self.a.settings.staging.enabled or not (
                    0 <= v.thrust < 100 and 0 <= c.throttle < 0.01):
                if now >= self.coast_report:
                    self.note(now, "Ожидание отключения. " + self.readings(v))
                    self.coast_report = now + 4
                if not self.cut_retried and not self.a.enabled and not self.a.settings.staging.enabled:
                    self.cut_retried = True
                    c.throttle = 0.
                    self.note(now, "Повторная команда убрать газ после отключения MechJeb")
                return
            require(150000 <= v.orbit.apoapsis_altitude <= 210000 and
                    v.flight(v.orbit.body.reference_frame).vertical_speed > 0,
                    "Изменились условия подъёма. " + self.readings(v))
            self.note(now, "Отключение подтверждено. " + self.readings(v))
            self.own_ascent = False
            if c.current_stage == 9:
                require(40000 < v.mass < 85000 and self.terrier.part.vessel == v,
                        "Неожиданная масса центра или потерян Terrier.")
                self.advance_stage(v, now, 8)
            else:
                require(c.current_stage in (7, 8), "Боковые блоки не отделились или пропущена ступень.")
            self.transition("upper", now, "Проверка отделения центрального блока")
            return
        if self.phase == "upper":
            if c.current_stage == 9 or v.mass > 21000:
                return
            require(c.current_stage in (7,8) and v.mass > 10000 and self.terrier.part.vessel == v,
                    "После отделения не найдена орбитальная сборка.")
            if not self.terrier.active:
                require(c.throttle < 0.01, "Нужен нулевой газ перед включением Terrier.")
                self.terrier.active = True
            if c.current_stage == 8 and not self.fairing.jettisoned:
                self.advance_stage(v, now, 7)
            self.transition("check", now, f"Масса после отделения {v.mass:.0f} кг")
            return
        if not self.fairing.jettisoned or not self.terrier.active or self.terrier.available_thrust < 45000:
            return
        require(self.terrier.part.vessel == v and 10000 < v.mass < 21000,
                "Проверьте орбитальный блок.")
        require(not c.nodes and not self.m.executing_node, "Перед разгоном уже есть другой узел.")
        orbit = v.orbit
        if orbit.apoapsis_altitude < ORBIT - 2000 and not self.boosted:
            require(orbit.apoapsis_altitude >= 150000 and orbit.time_to_apoapsis > 100,
                    "Доразгон невозможен. " + self.readings(v))
            pilot = v.auto_pilot
            pilot.reference_frame = v.orbital_reference_frame
            pilot.target_direction = (0, 1, 0)  # по орбитальной скорости
            pilot.engaged = True
            self.boosting = self.boosted = True
            self.burn_since = None
            self.transition("boost", now, f"Доразгон на Terrier. Ap {orbit.apoapsis_altitude/1000:.2f} км")
            return
        require(190000 <= orbit.apoapsis_altitude <= 210000 and orbit.time_to_apoapsis > 100,
                "За пределами окна кругового разгона.")
        op = self.m.operation_circularize
        self.change(op.time_selector, "time_reference", self.mj.TimeReference.apoapsis)
        self.change(self.m, "rcs_only", False)
        self.verify_ship(v)
        nodes = op.make_nodes()
        require(len(nodes) == 1, "Нужен ровно один узел кругового разгона.")
        self.pending = nodes[0]
        self.node_ut = self.pending.ut
        predicted = self.pending.orbit
        require(len(c.nodes) == 1 and abs(self.node_ut-now-orbit.time_to_apoapsis) < 15 and
                190000 <= predicted.periapsis_altitude <= predicted.apoapsis_altitude <= 210000,
                "Узел разгона не даёт ожидаемую орбиту.")
        self.verify_ship(v)
        self.own_burn = True
        self.m.execute_next_node()
        self.transition("circle", now, f"Команда кругового разгона в апоцентре через {self.node_ut-now:.1f} с")

    def descent(self, v, now):
        f = v.flight(v.orbit.body.reference_frame)
        if self.phase == "return":
            if f.vertical_speed >= 0 or f.mean_altitude > 25000:
                return
            require(15000 < f.mean_altitude and v.thrust < 100 and v.control.throttle < 0.01 and
                    not v.control.nodes and self.separator.part.vessel == v and not self.separator.decoupled,
                    "Проверьте высоту и разделение аппарата вручную.")
            self.verify_ship(v)
            self.transition("capsule", now, "Команда разделителю 4. Ступени 6, 5 и кресло не активируются")
            self.separator.decouple()
            return
        if self.phase == "capsule":
            if now-self.since < 2:
                return
            require(300 < v.mass < 5000 and all(p.part.vessel == v for p in self.chutes),
                    "Отделение капсулы не подтверждено. Проверьте корабль вручную.")
            # Попытка вернуть камеру: заново назначаем капсулу активным аппаратом.
            self.verify_ship(v)
            try:
                self.sc.active_vessel = v
                self.note(now, "Камера: повторно выбран аппарат капсулы")
            except Exception as exc:
                self.note(now, f"Камера: не удалось выбрать капсулу. {exc}")
            self.watching = True
            self.transition("wait_chutes", now, f"Капсула {v.mass:.0f} кг. Ожидание условий для парашютов")
            for i, p in enumerate(self.chutes, 1):
                old = read(lambda: p.deploy_altitude)
                if self.early_chutes and isinstance(old, (int, float)) and old < 2500:
                    self.verify_ship(v)
                    try:
                        if p.state == self.sc.ParachuteState.stowed:
                            p.deploy_altitude = 2500.
                    except Exception as exc:
                        self.note(now, f"Парашют {i}. Не удалось изменить настройку. {exc}")
                actual = read(lambda: p.deploy_altitude)
                self.note(now, f"Парашют {i}. Высота раскрытия была {old} м, сейчас {actual} м")
        if self.phase == "wait_chutes":
            if f.surface_altitude > 5000 or f.vertical_speed >= 0:
                return
            if f.surface_altitude <= 400:
                self.transition("manual", now, "Ниже 400 м. Выпуск вручную! Запись продолжается")
                return
            safe = self.sc.ParachuteSafeState.safe
            if not all(read(lambda: p.safe_state) == safe for p in self.chutes):
                if f.surface_altitude < 2000 and not self.warned:
                    self.warned = True
                    self.note(now, "Ниже 2 км. Безопасный выпуск не подтверждён. Проверьте капсулу!")
                return
            for i, p in enumerate(self.chutes, 1):
                self.verify_ship(v)
                try:
                    if p.part.vessel != v or p.safe_state != safe or p.state != self.sc.ParachuteState.stowed:
                        self.note(now, f"Парашют {i}. Условия изменились. Проверьте вручную!")
                        continue
                    p.deploy()
                    self.note(now, f"Парашют {i}. Команда выпуска отправлена")
                except Exception as exc:
                    self.note(now, f"Парашют {i}. Проверьте выпуск вручную! {exc}")
            self.transition("opening", now, "Проверка фактического раскрытия")
        elif self.phase == "opening":
            if self.trim_landing and self.trim_index < len(self.trim_steps):
                self.trim_capsule(v, now, f)
                return
            if all(p == self.sc.ParachuteState.deployed for p in self.chute_states):
                self.transition("manual", now, "Все три купола раскрыты. Запись до посадки")
        elif self.phase == "checking_trim":
            self.check_trim(v, now)

    def trim_capsule(self, v, now, f):
        if v.crew_count != 0:
            self.trim_index = len(self.trim_steps)
            self.note(now, "На борту есть экипаж. Боковые узлы остаются на капсуле.")
            return
        if f.surface_altitude < 700:
            self.trim_index = len(self.trim_steps)
            self.note(now, "Высота ниже 700 м. Пропущено отделение оставшихся боковых узлов.")
            return
        effective = (self.sc.ParachuteState.semi_deployed, self.sc.ParachuteState.deployed)
        if not all(p in effective for p in self.chute_states):
            return
        if not (f.vertical_speed < 0 and f.speed <= 150):
            return
        stage, name, decoupler, branch = self.trim_steps[self.trim_index]
        self.verify_ship(v)
        # Сохраняем идентификаторы до команды. После неё сам разделитель
        # может оказаться на выгруженном объекте, даже если всё сработало.
        try:
            before = list(v.parts.all)
            separator_part = decoupler.part
            available = (not decoupler.decoupled and separator_part in before
                         and all(p in before for p in branch)
                         and all(c.part.vessel == v for c in self.chutes))
        except Exception as exc:
            self.stop_trim(now, f"Ступень {stage}. Ошибка чтения состава: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
            return
        if not available or v.control.throttle >= 0.01 or v.thrust >= 100:
            self.stop_trim(now, f"Ступень {stage}. Изменился состав капсулы или включена тяга.")
            return
        if self.sc.warp_rate != 1 or self.sc.physics_warp_factor != 0:
            return
        self.retained = [p for p in before if p != separator_part and p not in branch]
        self.mass_before_trim = v.mass
        self.transition("checking_trim", now, f"Отделение {stage} ({name}). Масса {v.mass:.0f} кг")
        try:
            decoupler.decouple()
        except Exception as exc:
            # Ответ kRPC может потеряться после фактического сброса.
            # Повторный запуск разделителя запрещён до выяснения результата.
            detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            self.note(now, f"Ступень {stage}. kRPC: {detail}. Проверяем капсулу без повтора команды.")

    def stop_trim(self, now, reason):
        self.trim_index = len(self.trim_steps)
        self.transition("opening", now, reason + " Дальнейший сброс отменён. Запись продолжается.")

    def check_trim(self, v, now):
        stage, name, _, branch = self.trim_steps[self.trim_index]
        elapsed = now-self.since
        if elapsed < 3:
            return
        # Сравнение ссылок на детали выполняется клиентом по ID.
        # Все новые данные запрашиваем только у активной капсулы.
        current = read(lambda: v.parts.all, None)
        mass = v.mass
        drop = self.mass_before_trim - mass
        if current and 10 < drop < 500 and all(p not in current for p in branch):
            if not all(p in current for p in self.retained):
                self.stop_trim(now, f"Ступень {stage}. Потеряны дополнительные детали.")
                return
            if all(read(lambda: c.part.vessel == v, False) for c in self.chutes):
                self.trim_index += 1
                self.transition("opening", now, f"Подтверждено отделение {stage} ({name}). "
                                f"Масса {mass:.0f} кг (−{drop:.0f} кг)")
                return
        if elapsed >= 10:
            self.stop_trim(now, f"Отделение {stage} ({name}) не подтверждено. Масса {mass:.0f} кг.")

    def monitor(self, v, now, state):
        f = v.flight(v.orbit.body.reference_frame)
        h = f.surface_altitude
        vz = f.vertical_speed
        self.chute_states = [read(lambda: p.state) for p in self.chutes]
        states = [label(p) for p in self.chute_states]
        status = [label(state), *states]
        if self.landing_file is not None:
            csv.writer(self.landing_file).writerow([
                round(now-self.start, 3), now, v.name, label(state), h, f.mean_altitude,
                vz, read(lambda: f.speed), v.mass, read(lambda: v.crew_count), *states])
            self.landing_file.flush()
        if status != self.last_status or now >= self.next_report:
            self.note(now, f"{status[0]} | над поверхностью {h:.1f} м | vz {vz:.1f} м/с | "
                           + " / ".join(states))
            self.last_status = status
            self.next_report = now + (2 if h < 1500 else 10)
        if state in (self.sc.VesselSituation.landed, self.sc.VesselSituation.splashed):
            return True
        if h < 350 and not self.low_warning:
            if not all(p == self.sc.ParachuteState.deployed for p in self.chute_states):
                self.low_warning = True
                self.note(now, "Ниже 350 м. Три купола не подтверждены! Запись продолжается")
        return False

    def confirm(self, v, now, state):
        self.verify_ship(v)
        require(v.situation == state, "Статус изменился. Посадка не подтверждена.")
        require(label(read(lambda: v.type)) not in ("debris", "?"), "Обломок или тип неизвестен. Посадка капсулы не подтверждена.")
        if self.trim_landing:
            require(all(read(lambda: p.part.vessel == v, False) for p in self.chutes) and v.mass > 900,
                    "Посадка целой капсулы не подтверждена. Проверьте F3.")
        where = "на суше" if state == self.sc.VesselSituation.landed else "на воде"
        crew = read(lambda: v.crew_count)
        self.note(now, f"{v.name} с AR202 {where} ({label(state)}) не менее 3 с. "
                       f"Масса {v.mass:.0f} кг. Число членов экипажа {crew}. Проверьте целостность в F3")

    def update(self, vessel, now, state):
        if self.phase == "manual" and not self.watching:
            return
        require(math.isfinite(now) and now >= self.start-1, "Проверьте время в игре.")
        if self.last is not None:
            require(now >= self.last, "Время пошло назад.")
            if now-self.last < 0.5:
                return
        self.last = now
        self.verify_ship(vessel)
        if self.watching:
            if self.monitor(vessel, now, state) or self.phase == "manual":
                return
        c = vessel.control
        elapsed = now-self.start
        if c.current_stage != self.stage:
            self.stage = c.current_stage
            self.note(now, f"Текущая ступень {self.stage}. Масса {vessel.mass:.0f} кг")
        if self.phase == "up":
            if elapsed >= 450:
                raise RuntimeError("За 450 с не завершён этап выведения. " + self.readings(vessel))
            require(elapsed < 15 or state != self.sc.VesselSituation.pre_launch, "Старт не состоялся.")
            if elapsed > 85 and c.current_stage > 9:
                raise RuntimeError("Не подтверждён сброс боковых блоков. Проверьте ступени в игре.")
            if elapsed < 70:
                return
            self.begin_coast(vessel, now)
        elif self.phase == "boost":
            self.boost(vessel, now)
        elif self.phase in ("coast", "upper", "check"):
            self.prepare(vessel, now)
        elif self.phase in ("orbit_wait", "fast", "normalize"):
            self.orbit_wait(vessel, now)
        elif self.phase in ("circle", "burn"):
            require(now <= self.node_ut+180, "Истекло время выполнения манёвра.")
            if self.m.executing_node or now-self.since < 3:
                return
            require(now >= self.node_ut-3 and not c.nodes, "Выполнение узла оборвалось. Проверьте игру.")
            self.pending = None
            self.own_burn = False
            if self.phase == "circle":
                self.plan(vessel, now)
                return
            pe = vessel.orbit.periapsis_altitude
            self.note(now, f"После торможения Pe {pe/1000:.3f} км")
            self.cleanup()
            if self.auto_return and abs(pe-PERI) <= NODE_TOLERANCE:
                self.transition("return", now, "Пилот контролирует ориентацию. Отделение капсулы на снижении у 25 км")
                if self.trim_landing:
                    self.note(now, "Сделайте отдельное сохранение до входа в атмосферу для повторения спуска.")
            else:
                self.transition("manual", now, "Спуск и парашюты вручную. Проверьте перицентр")
        else:
            self.descent(vessel, now)


    def cleanup(self):
        if self.own_warp:
            try:
                self.stop_warp()
            except Exception:
                print("Не удалось отключить ускорение. Верните ×1 в KSP вручную.")
        if self.marker is None or not self.saved:
            return
        try:
            self.verify_ship(self.sc.active_vessel)
        except Exception:
            print("Нет доступа к исходному аппарату. Проверьте автопилот в самой игре.")
            return
        if self.boosting:
            with suppress(Exception):
                self.stop_boost(self.sc.active_vessel)
        if self.own_ascent or self.own_burn:
            with suppress(Exception):
                self.a.enabled = False
            with suppress(Exception):
                if self.m.executing_node:
                    self.m.abort_node_execution()
            with suppress(Exception):
                self.sc.active_vessel.control.throttle = 0.
        if self.pending is not None and not self.borrowed_node:
            with suppress(Exception):
                self.pending.remove()
        while self.saved:
            obj,key,val = self.saved.pop()
            try:
                setattr(obj,key,val)
            except Exception:
                print("Проверьте настройку MechJeb",key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fly", action="store_true", help="выполнить игровой старт и два манёвра")
    parser.add_argument("--auto-return", action="store_true", help="помощь с капсулой и тремя парашютами")
    speeds = parser.add_mutually_exclusive_group()
    speeds.add_argument("--fast", action="store_true", help="ожидание на орбите до ×10")
    speeds.add_argument("--fast50", action="store_true", help="ожидание на орбите до ×50 с переходом на ×10 и ×1")
    parser.add_argument("--early-chutes", action="store_true", help="попробовать повысить высоту полного раскрытия до 2500 м")
    parser.add_argument("--trim-landing", action="store_true", help="отделить адаптер и пустой блок кресла на спуске")
    parser.add_argument("--resume-orbit", action="store_true", help="продолжить с круговой орбиты до торможения")
    parser.add_argument("--resume-descent", action="store_true", help="начать с сохранения после торможения")
    parser.add_argument("--port", type=int, default=50000)
    args = parser.parse_args()
    if args.resume_orbit and (args.fly or args.resume_descent):
        parser.error("--resume-orbit запускается без --fly и --resume-descent")
    if args.resume_descent and (args.fly or args.fast or args.fast50):
        parser.error("--resume-descent запускается без --fly и флагов ускорения")
    auto_return = args.auto_return or args.resume_descent or args.resume_orbit
    if (args.early_chutes or args.trim_landing) and not auto_return:
        parser.error("--early-chutes и --trim-landing требуют автоматического спуска")
    conn = telemetry.connect(args.port,50001)
    mission = Mission(conn, auto_return, args.fast, args.early_chutes, args.fast50,
                      args.trim_landing, args.resume_descent, args.resume_orbit)
    try:
        v = mission.preflight()
        if args.resume_descent or args.resume_orbit:
            print("Аппарат проверен.", v.name, "Pe", round(v.orbit.periapsis_altitude), "м")
        else:
            print("Проверка пройдена.", v.name, "Следующая ступень 10. Модуль MechJeb доступен.")
        if not (args.fly or args.resume_descent or args.resume_orbit):
            print("Команды старта и управления не отправлялись.")
            return
        tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = telemetry.ROOT/"logs"/tag
        folder.mkdir(parents=True,exist_ok=False)
        print("Папка журналов", folder, flush=True)
        with (folder/"events.csv").open("x", encoding="utf-8-sig", newline="") as out:
            mission.event_file = out
            csv.writer(out).writerow(["time_from_command_s", "event"])
            out.flush()
            try:
                with (folder/"landing.csv").open("x", encoding="utf-8-sig", newline="") as landing:
                    mission.landing_file = landing
                    csv.writer(landing).writerow(["time_from_command_s", "ut_s", "vessel", "situation",
                        "agl_m", "altitude_m", "vertical_speed_m_s", "surface_speed_m_s", "mass_kg",
                        "crew_count", "chute_1", "chute_2", "chute_3"])
                    landing.flush()
                    telemetry.record(conn, folder/"flight.csv", mission=mission)
            except (Exception, KeyboardInterrupt) as exc:
                (folder/"error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                if mission.start is not None:
                    mission.note(mission.last or mission.start, f"Прерывание на этапе {mission.phase}. {exc}")
                raise
            finally:
                mission.cleanup()
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        raise SystemExit(f"Программа остановлена. Проверьте управление в KSP. {exc}")

