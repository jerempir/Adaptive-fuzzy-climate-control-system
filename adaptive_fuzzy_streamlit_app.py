import random
from copy import deepcopy

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


# ============================================================
# Адаптивная демонстрация нечеткой логики
# Тема: управление комфортом по температуре, влажности и обратной связи пользователя
#
# Запуск:
#   pip install streamlit numpy matplotlib
#   python -m streamlit run adaptive_fuzzy_streamlit_app.py
# ============================================================

EPS = 1e-12


# ----------------------------
# Функции принадлежности
# ----------------------------

def left_shoulder(x: np.ndarray | float, start_fall: float, end_fall: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if end_fall <= start_fall:
        end_fall = start_fall + EPS

    y = np.zeros_like(x, dtype=float)
    y[x <= start_fall] = 1.0

    mask = (x > start_fall) & (x < end_fall)
    y[mask] = (end_fall - x[mask]) / (end_fall - start_fall)

    y[x >= end_fall] = 0.0
    return np.clip(y, 0.0, 1.0)


def right_shoulder(x: np.ndarray | float, start_rise: float, full_value: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if full_value <= start_rise:
        full_value = start_rise + EPS

    y = np.zeros_like(x, dtype=float)
    y[x <= start_rise] = 0.0

    mask = (x > start_rise) & (x < full_value)
    y[mask] = (x[mask] - start_rise) / (full_value - start_rise)

    y[x >= full_value] = 1.0
    return np.clip(y, 0.0, 1.0)


def triangular(x: np.ndarray | float, left: float, peak: float, right: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if peak <= left:
        peak = left + EPS
    if right <= peak:
        right = peak + EPS

    y = np.zeros_like(x, dtype=float)
    rising = (x >= left) & (x <= peak)
    y[rising] = (x[rising] - left) / (peak - left)

    falling = (x > peak) & (x <= right)
    y[falling] = (right - x[falling]) / (right - peak)
    return np.clip(y, 0.0, 1.0)


def scalar_value(value: float, membership_function) -> float:
    return float(membership_function(np.array([value], dtype=float))[0])


def fuzzy_and3(a: float, b: float, c: float, method: str) -> float:
    if method == "произведение":
        return float(a * b * c)
    return float(min(a, b, c))


def apply_implication(consequent_curve: np.ndarray, activation: float, method: str) -> np.ndarray:
    if method == "масштабирование":
        return consequent_curve * activation
    return np.minimum(consequent_curve, activation)


def aggregate_curves(curves: list[np.ndarray], method: str, x: np.ndarray) -> np.ndarray:
    if not curves:
        return np.zeros_like(x)

    stacked = np.vstack(curves)
    if method == "ограниченная сумма":
        return np.clip(np.sum(stacked, axis=0), 0.0, 1.0)
    return np.max(stacked, axis=0)


def defuzzify(x: np.ndarray, y: np.ndarray, method: str) -> float:
    area = np.trapezoid(y, x)
    if area <= EPS:
        return 0.0

    if method == "центр тяжести":
        return float(np.trapezoid(x * y, x) / area)

    if method == "биссектор площади":
        cumulative = np.concatenate([[0.0], np.cumsum((y[:-1] + y[1:]) * np.diff(x) / 2)])
        return float(np.interp(area / 2, cumulative, x))

    if method == "среднее максимумов":
        max_y = np.max(y)
        xs = x[np.isclose(y, max_y, atol=1e-6)]
        return float(np.mean(xs)) if len(xs) else 0.0

    return float(np.trapezoid(x * y, x) / area)


# ----------------------------
# Начальные параметры и правила
# ----------------------------

def default_params() -> dict:
    return {
        "temp_cold": [18.0, 23.0],
        "temp_comfort": [20.0, 24.0, 29.0],
        "temp_hot": [25.0, 31.0],
        "hum_dry": [25.0, 45.0],
        "hum_normal": [35.0, 55.0, 75.0],
        "hum_humid": [60.0, 80.0],
        "fan_low": [20.0, 45.0],
        "fan_medium": [35.0, 55.0, 75.0],
        "fan_high": [65.0, 85.0],
    }


def clip_params(params: dict) -> dict:
    p = deepcopy(params)

    def ordered_pair(name, low, high, min_width=0.5):
        a, b = p[name]
        a = float(np.clip(a, low, high - min_width))
        b = float(np.clip(b, a + min_width, high))
        p[name] = [a, b]

    def ordered_triple(name, low, high, min_width=0.5):
        a, b, c = p[name]
        a = float(np.clip(a, low, high - 2 * min_width))
        b = float(np.clip(b, a + min_width, high - min_width))
        c = float(np.clip(c, b + min_width, high))
        p[name] = [a, b, c]

    ordered_pair("temp_cold", 10.0, 40.0)
    ordered_triple("temp_comfort", 10.0, 40.0)
    ordered_pair("temp_hot", 10.0, 40.0)

    ordered_pair("hum_dry", 0.0, 100.0, 1.0)
    ordered_triple("hum_normal", 0.0, 100.0, 1.0)
    ordered_pair("hum_humid", 0.0, 100.0, 1.0)

    ordered_pair("fan_low", 0.0, 100.0, 1.0)
    ordered_triple("fan_medium", 0.0, 100.0, 1.0)
    ordered_pair("fan_high", 0.0, 100.0, 1.0)
    return p


def build_membership_functions(params: dict):
    p = params
    temp_mf = {
        "холодно": lambda x: left_shoulder(x, p["temp_cold"][0], p["temp_cold"][1]),
        "комфортно": lambda x: triangular(x, p["temp_comfort"][0], p["temp_comfort"][1], p["temp_comfort"][2]),
        "жарко": lambda x: right_shoulder(x, p["temp_hot"][0], p["temp_hot"][1]),
    }
    hum_mf = {
        "сухо": lambda x: left_shoulder(x, p["hum_dry"][0], p["hum_dry"][1]),
        "норма": lambda x: triangular(x, p["hum_normal"][0], p["hum_normal"][1], p["hum_normal"][2]),
        "влажно": lambda x: right_shoulder(x, p["hum_humid"][0], p["hum_humid"][1]),
    }
    fan_mf = {
        "низкая": lambda x: left_shoulder(x, p["fan_low"][0], p["fan_low"][1]),
        "средняя": lambda x: triangular(x, p["fan_medium"][0], p["fan_medium"][1], p["fan_medium"][2]),
        "высокая": lambda x: right_shoulder(x, p["fan_high"][0], p["fan_high"][1]),
    }
    delta_mf = {
        "уменьшить": lambda x: left_shoulder(x, -16.0, -3.0),
        "оставить": lambda x: triangular(x, -8.0, 0.0, 8.0),
        "увеличить": lambda x: right_shoulder(x, 3.0, 16.0),
    }
    return temp_mf, hum_mf, fan_mf, delta_mf


def default_rules() -> list[dict]:
    rules = []
    idx = 1

    def add(t, h, v, action, base_weight=0.65):
        nonlocal idx
        rules.append({
            "id": f"R{idx}",
            "temperature": t,
            "humidity": h,
            "fan": v,
            "action": action,
            "weight": float(base_weight),
        })
        idx += 1

    fan_terms = ["низкая", "средняя", "высокая"]

    # Холод: вентилятор скорее уменьшаем, при низкой скорости оставляем.
    for h in ["сухо", "норма", "влажно"]:
        add("холодно", h, "низкая", "оставить", 0.70)
        add("холодно", h, "средняя", "уменьшить", 0.75)
        add("холодно", h, "высокая", "уменьшить", 0.85)

    # Комфортная температура.
    for v in fan_terms:
        add("комфортно", "сухо", v, "оставить" if v != "высокая" else "уменьшить", 0.60)
        add("комфортно", "норма", v, "оставить", 0.80)
        add("комфортно", "влажно", v, "увеличить" if v == "низкая" else "оставить", 0.65)

    # Жара: увеличиваем, если скорость не высокая; при высокой чаще оставляем.
    for h in ["сухо", "норма", "влажно"]:
        add("жарко", h, "низкая", "увеличить", 0.85)
        add("жарко", h, "средняя", "увеличить", 0.75 if h != "влажно" else 0.90)
        add("жарко", h, "высокая", "оставить", 0.65)

    return rules


def params_to_rows(params: dict) -> list[dict]:
    names = {
        "temp_cold": "T: холодно",
        "temp_comfort": "T: комфортно",
        "temp_hot": "T: жарко",
        "hum_dry": "H: сухо",
        "hum_normal": "H: норма",
        "hum_humid": "H: влажно",
        "fan_low": "V: низкая",
        "fan_medium": "V: средняя",
        "fan_high": "V: высокая",
    }
    rows = []
    for key, value in params.items():
        rows.append({
            "Терм": names.get(key, key),
            "Параметры": ", ".join(f"{v:.1f}" for v in value),
        })
    return rows


# ----------------------------
# Нечеткий вывод
# ----------------------------

def infer_delta(
    temperature: float,
    humidity: float,
    fan_speed: float,
    params: dict,
    rules: list[dict],
    and_method: str,
    implication_method: str,
    aggregation_method: str,
    defuzz_method: str,
):
    temp_mf, hum_mf, fan_mf, delta_mf = build_membership_functions(params)

    temp_degrees = {name: scalar_value(temperature, fn) for name, fn in temp_mf.items()}
    hum_degrees = {name: scalar_value(humidity, fn) for name, fn in hum_mf.items()}
    fan_degrees = {name: scalar_value(fan_speed, fn) for name, fn in fan_mf.items()}

    x_delta = np.linspace(-25, 25, 800)
    delta_curves = {name: fn(x_delta) for name, fn in delta_mf.items()}

    output_curves = []
    rows = []

    for rule in rules:
        t_degree = temp_degrees[rule["temperature"]]
        h_degree = hum_degrees[rule["humidity"]]
        f_degree = fan_degrees[rule["fan"]]
        condition_strength = fuzzy_and3(t_degree, h_degree, f_degree, and_method)
        activation = float(np.clip(condition_strength * rule["weight"], 0.0, 1.0))
        implied = apply_implication(delta_curves[rule["action"]], activation, implication_method)
        output_curves.append(implied)
        rows.append({
            "Правило": rule["id"],
            "Условие": f'{rule["temperature"]} ∧ {rule["humidity"]} ∧ V={rule["fan"]}',
            "Действие": rule["action"],
            "Вес": round(rule["weight"], 3),
            "Активация": round(activation, 3),
        })

    aggregated = aggregate_curves(output_curves, aggregation_method, x_delta)
    crisp_delta = defuzzify(x_delta, aggregated, defuzz_method)

    if crisp_delta > 3:
        action_label = "увеличить"
    elif crisp_delta < -3:
        action_label = "уменьшить"
    else:
        action_label = "оставить"

    return {
        "delta": crisp_delta,
        "action": action_label,
        "new_speed": float(np.clip(fan_speed + crisp_delta, 0, 100)),
        "rule_rows": rows,
        "aggregated": aggregated,
        "x_delta": x_delta,
        "delta_curves": delta_curves,
        "degrees": {"temperature": temp_degrees, "humidity": hum_degrees, "fan": fan_degrees},
    }


# ----------------------------
# Обучение параметров
# ----------------------------

def ema(old: float, target: float, lr: float) -> float:
    return float((1.0 - lr) * old + lr * target)


def update_pair(params: dict, key: str, center: float, half_width: float, lr: float):
    a, b = params[key]
    params[key] = [ema(a, center - half_width, lr), ema(b, center + half_width, lr)]


def update_triple(params: dict, key: str, center: float, half_width: float, lr: float):
    a, b, c = params[key]
    params[key] = [ema(a, center - half_width, lr), ema(b, center, lr), ema(c, center + half_width, lr)]


def update_right_shoulder(params: dict, key: str, start_target: float, full_target: float, lr: float):
    start, full = params[key]
    params[key] = [ema(start, start_target, lr), ema(full, full_target, lr)]


def update_left_shoulder(params: dict, key: str, start_target: float, end_target: float, lr: float):
    start, end = params[key]
    params[key] = [ema(start, start_target, lr), ema(end, end_target, lr)]


def normalize_label(label: str) -> str:
    return {
        "очень жарко": "жарко",
        "очень душно": "душно",
        "очень холодно": "холодно",
    }.get(label, label)


def label_intensity(label: str) -> float:
    return 1.65 if label.startswith("очень ") else 1.0


def update_membership_from_label(params: dict, label: str, temperature: float, humidity: float, fan_speed: float, lr: float):
    # Оценка состояния обучает именно интерпретацию термов.
    # Интенсивные оценки («очень жарко», «очень холодно», «очень душно»)
    # сильнее сдвигают соответствующую функцию принадлежности.
    base = normalize_label(label)
    intensity = label_intensity(label)
    lr_eff = float(np.clip(lr * intensity, 0.0, 0.85))

    if base == "комфортно":
        update_triple(params, "temp_comfort", temperature, 3.5, lr)
        update_triple(params, "hum_normal", humidity, 14.0, lr)
        update_triple(params, "fan_medium", fan_speed, 18.0, lr * 0.6)

    elif base == "жарко":
        if label == "очень жарко":
            # Текущее значение должно попадать ближе к области полной принадлежности «жарко».
            update_right_shoulder(params, "temp_hot", temperature - 5.5, temperature + 0.5, lr_eff)
        else:
            update_right_shoulder(params, "temp_hot", temperature - 3.5, temperature + 3.0, lr_eff)

    elif base == "душно":
        if label == "очень душно":
            update_right_shoulder(params, "hum_humid", humidity - 18.0, humidity + 1.0, lr_eff)
            update_right_shoulder(params, "temp_hot", temperature - 5.0, temperature + 2.0, lr_eff * 0.25)
        else:
            update_right_shoulder(params, "hum_humid", humidity - 10.0, humidity + 8.0, lr_eff)
            # Духота обычно связана и с влажностью, и с тепловым восприятием.
            update_right_shoulder(params, "temp_hot", temperature - 4.0, temperature + 4.0, lr_eff * 0.25)

    elif base == "холодно":
        if label == "очень холодно":
            # Текущее значение должно попадать ближе к области полной принадлежности «холодно».
            update_left_shoulder(params, "temp_cold", temperature + 0.5, temperature + 5.5, lr_eff)
        else:
            update_left_shoulder(params, "temp_cold", temperature - 3.0, temperature + 3.5, lr_eff)

    elif base == "сильно дует":
        update_right_shoulder(params, "fan_high", fan_speed - 12.0, fan_speed + 6.0, lr_eff)

    return clip_params(params)


def active_rules_for_state(temperature, humidity, fan_speed, params, rules, and_method):
    temp_mf, hum_mf, fan_mf, _ = build_membership_functions(params)
    td = {name: scalar_value(temperature, fn) for name, fn in temp_mf.items()}
    hd = {name: scalar_value(humidity, fn) for name, fn in hum_mf.items()}
    fd = {name: scalar_value(fan_speed, fn) for name, fn in fan_mf.items()}

    active = []
    for rule in rules:
        strength = fuzzy_and3(td[rule["temperature"]], hd[rule["humidity"]], fd[rule["fan"]], and_method)
        if strength > 0.001:
            active.append((rule["id"], strength, rule["action"]))
    return active


def update_rule_weights(rules: list[dict], active: list[tuple[str, float, str]], desired_action: str, lr: float):
    active_by_id = {rule_id: strength for rule_id, strength, _ in active}
    for rule in rules:
        strength = active_by_id.get(rule["id"], 0.0)
        if strength <= 0:
            continue

        if rule["action"] == desired_action:
            rule["weight"] = rule["weight"] + lr * strength * (1.0 - rule["weight"])
        else:
            rule["weight"] = rule["weight"] - 0.55 * lr * strength * rule["weight"]

        rule["weight"] = float(np.clip(rule["weight"], 0.05, 1.0))

    return rules


def desired_action_from_problem(problem_label: str | None, fallback_label: str | None = None) -> str:
    label = normalize_label(problem_label or fallback_label or "комфортно")
    if label in ["жарко", "душно"]:
        return "увеличить"
    if label in ["холодно", "сильно дует"]:
        return "уменьшить"
    return "оставить"


def make_post_assessment(general_feedback: str, problem_label: str | None, initial_label: str) -> dict:
    """
    Двухэтапная обратная связь после действия.
    general_feedback: стало комфортно / стало лучше, но проблема осталась / без изменений / стало хуже.
    problem_label нужен только для случаев, где пользователь уточняет текущую проблему.
    """
    if general_feedback == "стало комфортно":
        return {
            "train_label": "комфортно",
            "desired_action": "оставить",
            "success": True,
            "display": "стало комфортно",
        }

    if general_feedback == "без изменений":
        # Дополнительный вопрос не нужен: проблема та же, что была до действия.
        return {
            "train_label": initial_label,
            "desired_action": desired_action_from_problem(initial_label),
            "success": False,
            "display": f"без изменений: {initial_label}",
        }

    label = problem_label or initial_label
    return {
        "train_label": label,
        "desired_action": desired_action_from_problem(label),
        "success": False,
        "display": f"{general_feedback}: {label}",
    }



# ----------------------------
# Симуляция пользователя
# ----------------------------

def simulated_user_scores(profile: str, temperature: float, humidity: float, fan_speed: float) -> dict[str, float]:
    if profile == "обычный пользователь":
        comfort_t, t_tol = 24.0, 2.7
        humid_limit = 68.0
        draft_limit = 78.0
    elif profile == "теплолюбивый пользователь":
        comfort_t, t_tol = 26.0, 2.4
        humid_limit = 72.0
        draft_limit = 72.0
    elif profile == "чувствителен к духоте":
        comfort_t, t_tol = 23.5, 2.2
        humid_limit = 58.0
        draft_limit = 82.0
    else:  # чувствителен к сквозняку
        comfort_t, t_tol = 24.0, 2.5
        humid_limit = 70.0
        draft_limit = 58.0

    cold_score = max(0.0, (comfort_t - t_tol - temperature) / 4.0)
    hot_score = max(0.0, (temperature - (comfort_t + t_tol)) / 4.0)
    humid_score = max(0.0, (humidity - humid_limit) / 22.0)
    draft_score = max(0.0, (fan_speed - draft_limit) / 25.0)

    # Вентилятор частично компенсирует жару и духоту, но может создавать дискомфорт от потока.
    hot_score = max(0.0, hot_score - fan_speed / 140.0)
    humid_score = max(0.0, humid_score - fan_speed / 170.0)

    return {
        "холодно": cold_score,
        "жарко": hot_score,
        "душно": humid_score,
        "сильно дует": draft_score,
    }


def simulated_user_label(profile: str, temperature: float, humidity: float, fan_speed: float) -> str:
    scores = simulated_user_scores(profile, temperature, humidity, fan_speed)
    worst_label, worst_score = max(scores.items(), key=lambda item: item[1])
    if worst_score < 0.22:
        return "комфортно"
    if worst_label == "жарко" and worst_score >= 0.78:
        return "очень жарко"
    if worst_label == "душно" and worst_score >= 0.78:
        return "очень душно"
    if worst_label == "холодно" and worst_score >= 0.78:
        return "очень холодно"
    return worst_label


def simulated_discomfort(profile: str, temperature: float, humidity: float, fan_speed: float) -> float:
    return max(simulated_user_scores(profile, temperature, humidity, fan_speed).values())


def run_simulation_iteration(profile: str, lr: float, and_method: str, implication_method: str, aggregation_method: str, defuzz_method: str):
    t = random.uniform(18.0, 33.0)
    h = random.uniform(30.0, 90.0)
    v = random.uniform(15.0, 85.0)

    initial_label = simulated_user_label(profile, t, h, v)
    initial_discomfort = simulated_discomfort(profile, t, h, v)
    st.session_state.params = update_membership_from_label(st.session_state.params, initial_label, t, h, v, lr)

    result = infer_delta(
        t, h, v, st.session_state.params, st.session_state.rules,
        and_method, implication_method, aggregation_method, defuzz_method,
    )
    v2 = result["new_speed"]
    post_label = simulated_user_label(profile, t, h, v2)
    post_discomfort = simulated_discomfort(profile, t, h, v2)

    if post_label == "комфортно":
        assessment = make_post_assessment("стало комфортно", None, initial_label)
    elif abs(post_discomfort - initial_discomfort) < 0.05:
        assessment = make_post_assessment("без изменений", None, initial_label)
    elif post_discomfort < initial_discomfort:
        assessment = make_post_assessment("стало лучше, но проблема осталась", post_label, initial_label)
    else:
        assessment = make_post_assessment("стало хуже", post_label, initial_label)

    if assessment["train_label"]:
        st.session_state.params = update_membership_from_label(
            st.session_state.params, assessment["train_label"], t, h, v2, lr
        )

    active = active_rules_for_state(t, h, v2, st.session_state.params, st.session_state.rules, and_method)
    st.session_state.rules = update_rule_weights(
        st.session_state.rules, active, assessment["desired_action"], lr
    )

    st.session_state.observations.append({
        "T": round(t, 1), "H": round(h, 0), "V до": round(v, 1),
        "Оценка до": initial_label, "Действие": result["action"],
        "ΔV": round(result["delta"], 1), "V после": round(v2, 1),
        "Оценка после": assessment["display"], "Успех": "да" if assessment["success"] else "нет",
    })
    st.session_state.success_history.append(1 if assessment["success"] else 0)



# ----------------------------
# Графики
# ----------------------------

def plot_membership_functions(x, curves, current_value, xlabel, title):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for label, curve in curves.items():
        ax.plot(x, curve, linewidth=2, label=label)
    if current_value is not None:
        ax.axvline(current_value, linestyle="--", linewidth=1.4)
        for curve in curves.values():
            ax.scatter([current_value], [float(np.interp(current_value, x, curve))], s=28)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Степень принадлежности")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_delta_output(x_delta, delta_curves, aggregated, crisp_delta):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    for label, curve in delta_curves.items():
        ax.plot(x_delta, curve, linewidth=1.8, alpha=0.75, label=label)
    ax.fill_between(x_delta, aggregated, alpha=0.28, label="итоговое множество")
    ax.plot(x_delta, aggregated, linewidth=2.2)
    ax.axvline(crisp_delta, linestyle="--", linewidth=1.6, label=f"ΔV = {crisp_delta:.1f}%")
    ax.set_xlabel("Изменение скорости вентилятора, процентные пункты")
    ax.set_ylabel("Степень принадлежности")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def plot_success_history(history):
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    if len(history) == 0:
        ax.text(0.5, 0.5, "Пока нет наблюдений", ha="center", va="center")
        ax.set_axis_off()
        return fig
    window = 10
    rates = []
    xs = []
    for i in range(len(history)):
        start = max(0, i - window + 1)
        rates.append(np.mean(history[start:i + 1]))
        xs.append(i + 1)
    ax.plot(xs, rates, linewidth=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Доля успешных действий")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ----------------------------
# Состояние Streamlit
# ----------------------------

st.set_page_config(
    page_title="Адаптивная нечеткая система комфорта",
    page_icon="∿",
    layout="wide",
)

if "params" not in st.session_state:
    st.session_state.params = default_params()
if "rules" not in st.session_state:
    st.session_state.rules = default_rules()
if "observations" not in st.session_state:
    st.session_state.observations = []
if "success_history" not in st.session_state:
    st.session_state.success_history = []
if "last_decision" not in st.session_state:
    st.session_state.last_decision = None
if "current_temperature" not in st.session_state:
    st.session_state.current_temperature = 27.0
if "current_humidity" not in st.session_state:
    st.session_state.current_humidity = 62.0
if "current_fan" not in st.session_state:
    st.session_state.current_fan = 45.0

# Streamlit запрещает менять значение ключа виджета после его создания
# в текущем цикле отрисовки. Поэтому все программные изменения
# значений ползунков выполняются здесь — ДО создания виджетов.
if "next_current_temperature" in st.session_state:
    st.session_state.current_temperature = float(st.session_state.pop("next_current_temperature"))
if "next_current_humidity" in st.session_state:
    st.session_state.current_humidity = float(st.session_state.pop("next_current_humidity"))
if "next_current_fan" in st.session_state:
    st.session_state.current_fan = float(st.session_state.pop("next_current_fan"))


def set_random_situation():
    st.session_state.current_temperature = float(random.uniform(18.0, 33.0))
    st.session_state.current_humidity = float(random.uniform(30.0, 90.0))
    st.session_state.current_fan = float(random.uniform(15.0, 85.0))
    st.session_state.last_decision = None


def reset_learning():
    st.session_state.params = default_params()
    st.session_state.rules = default_rules()
    st.session_state.observations = []
    st.session_state.success_history = []
    st.session_state.last_decision = None
    st.session_state.current_temperature = 27.0
    st.session_state.current_humidity = 62.0
    st.session_state.current_fan = 45.0

st.title("Адаптивная нечеткая система управления комфортом")
st.caption(
    "Пользователь не задает границы термов и не выбирает скорость вентилятора. "
    "Он сообщает субъективное состояние, а модель постепенно настраивает функции принадлежности и веса правил."
)

st.markdown(
    """
    <style>
    .small-note {color:#6B7280; font-size:0.92rem; line-height:1.35;}
    .block-container {padding-top:2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Текущая ситуация")
    st.button("Случайная ситуация", on_click=set_random_situation)

    temperature = st.slider(
        "Температура, °C",
        min_value=10.0,
        max_value=40.0,
        step=0.1,
        key="current_temperature",
    )
    humidity = st.slider(
        "Влажность, %",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="current_humidity",
    )
    fan_speed = st.slider(
        "Текущая скорость вентилятора, %",
        min_value=0.0,
        max_value=100.0,
        step=1.0,
        key="current_fan",
    )

    st.divider()
    st.header("Параметры обучения")
    learning_rate = st.slider(
        "Скорость обучения",
        min_value=0.01,
        max_value=0.60,
        value=0.18,
        step=0.01,
        help="В реальной системе значение должно быть маленьким. Для демонстрации можно увеличить, чтобы модель быстрее адаптировалась.",
    )

    st.divider()
    st.header("Операции вывода")
    and_method = st.selectbox("Операция «И»", ["минимум", "произведение"], index=0)
    implication_method = st.selectbox("Импликация", ["отсечение", "масштабирование"], index=0)
    aggregation_method = st.selectbox("Агрегация", ["максимум", "ограниченная сумма"], index=0)
    defuzz_method = st.selectbox("Дефаззификация", ["центр тяжести", "биссектор площади", "среднее максимумов"], index=0)

    st.divider()
    st.button("Сбросить обучение", on_click=reset_learning)

# Текущий вывод модели
current_result = infer_delta(
    temperature, humidity, fan_speed, st.session_state.params, st.session_state.rules,
    and_method, implication_method, aggregation_method, defuzz_method,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Температура", f"{temperature:.1f} °C")
m2.metric("Влажность", f"{humidity:.0f} %")
m3.metric("Скорость сейчас", f"{fan_speed:.0f} %")
m4.metric("Рекомендация модели", f"{current_result['delta']:+.1f} п.п.")

# ----------------------------
# Режим обучения
# ----------------------------

st.subheader("1. Обратная связь пользователя")

col_a, col_b = st.columns([1.0, 1.0])

with col_a:
    st.markdown("**Оценка текущего состояния**")
    state_label = st.radio(
        "Что ощущается сейчас?",
        ["комфортно", "жарко", "очень жарко", "душно", "очень душно", "холодно", "очень холодно", "сильно дует"],
        horizontal=False,
    )
    if st.button("Учесть оценку и рассчитать действие", type="primary"):
        # Сначала учим интерпретацию термов по текущей оценке.
        st.session_state.params = update_membership_from_label(
            st.session_state.params, state_label, temperature, humidity, fan_speed, learning_rate
        )

        # После обновления термов пересчитываем действие.
        result = infer_delta(
            temperature, humidity, fan_speed, st.session_state.params, st.session_state.rules,
            and_method, implication_method, aggregation_method, defuzz_method,
        )

        st.session_state.last_decision = {
            "temperature": temperature,
            "humidity": humidity,
            "fan_before": fan_speed,
            "fan_after": result["new_speed"],
            "initial_label": state_label,
            "action": result["action"],
            "delta": result["delta"],
        }
        st.rerun()

with col_b:
    st.markdown("**Действие системы и оценка результата**")
    if st.session_state.last_decision is None:
        st.info("Сначала зафиксируй оценку текущего состояния.")
    else:
        d = st.session_state.last_decision
        st.write(
            f"Модель предложила: **{d['action']}** скорость "
            f"на **{d['delta']:+.1f} п.п.**  "
            f"Новая скорость: **{d['fan_after']:.1f}%**"
        )

        general_feedback = st.radio(
            "Как изменилось состояние?",
            ["стало комфортно", "стало лучше, но проблема осталась", "без изменений", "стало хуже"],
            horizontal=False,
        )

        problem_after = None
        if general_feedback in ["стало лучше, но проблема осталась", "стало хуже"]:
            problem_after = st.radio(
                "Что именно сейчас не так?",
                ["жарко", "очень жарко", "душно", "очень душно", "холодно", "очень холодно", "сильно дует"],
                horizontal=False,
            )

        if st.button("Учесть результат"):
            t = d["temperature"]
            h = d["humidity"]
            v_after = d["fan_after"]

            assessment = make_post_assessment(general_feedback, problem_after, d["initial_label"])

            # Обратная связь после действия уточняет термы состояния при новой скорости.
            if assessment["train_label"]:
                st.session_state.params = update_membership_from_label(
                    st.session_state.params, assessment["train_label"], t, h, v_after, learning_rate
                )

            # Если стало комфортно, не усиливаем правило «увеличивать дальше».
            # Вместо этого обучаем правила для текущего нового состояния на действие «оставить».
            active = active_rules_for_state(t, h, v_after, st.session_state.params, st.session_state.rules, and_method)
            st.session_state.rules = update_rule_weights(
                st.session_state.rules, active, assessment["desired_action"], learning_rate
            )

            st.session_state.success_history.append(1 if assessment["success"] else 0)
            st.session_state.observations.append({
                "T": round(t, 1),
                "H": round(h, 0),
                "V до": round(d["fan_before"], 1),
                "Оценка до": d["initial_label"],
                "Действие": d["action"],
                "ΔV": round(d["delta"], 1),
                "V после": round(v_after, 1),
                "Оценка после": assessment["display"],
                "Успех": "да" if assessment["success"] else "нет",
            })
            # Нельзя напрямую менять st.session_state.current_fan здесь,
            # потому что ползунок с key="current_fan" уже создан выше.
            # Запоминаем новое значение и применяем его в начале следующего запуска.
            st.session_state.next_current_fan = v_after
            st.session_state.last_decision = None
            st.rerun()

st.markdown(
    '<div class="small-note">'
    'Логика обучения: оценка состояния обновляет функции принадлежности; оценка результата обновляет веса правил. '
    'Ответ «комфортно» трактуется как сигнал остановки: модель усиливает действие «оставить», а не продолжает разгонять вентилятор.'
    '</div>',
    unsafe_allow_html=True,
)

# ----------------------------
# Автообучение для демонстрации
# ----------------------------

with st.expander("Быстрая имитация пользователя", expanded=False):
    scol1, scol2, scol3 = st.columns([0.45, 0.25, 0.30])
    with scol1:
        profile = st.selectbox(
            "Профиль пользователя",
            ["обычный пользователь", "теплолюбивый пользователь", "чувствителен к духоте", "чувствителен к сквозняку"],
        )
    with scol2:
        n_iterations = st.slider("Количество ситуаций", 5, 100, 25, 5)
    with scol3:
        st.write("")
        st.write("")
        if st.button("Запустить автообучение"):
            for _ in range(n_iterations):
                run_simulation_iteration(
                    profile, learning_rate, and_method, implication_method, aggregation_method, defuzz_method
                )
            st.rerun()

    st.markdown(
        '<div class="small-note">'
        'Имитация нужна только для защиты: она быстро создает много наблюдений, чтобы было видно, '
        'как параметры функций принадлежности и веса правил меняются после обратной связи.'
        '</div>',
        unsafe_allow_html=True,
    )

# ----------------------------
# Вкладки анализа
# ----------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Функции принадлежности",
    "Правила и действия",
    "Параметры после обучения",
    "История обучения",
    "Интерпретация",
])

with tab1:
    temp_mf, hum_mf, fan_mf, _ = build_membership_functions(st.session_state.params)
    x_temp = np.linspace(10, 40, 800)
    x_hum = np.linspace(0, 100, 800)
    x_fan = np.linspace(0, 100, 800)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.pyplot(plot_membership_functions(
            x_temp, {k: v(x_temp) for k, v in temp_mf.items()}, temperature, "Температура, °C", "Температура"
        ))
    with c2:
        st.pyplot(plot_membership_functions(
            x_hum, {k: v(x_hum) for k, v in hum_mf.items()}, humidity, "Влажность, %", "Влажность"
        ))
    with c3:
        st.pyplot(plot_membership_functions(
            x_fan, {k: v(x_fan) for k, v in fan_mf.items()}, fan_speed, "Скорость, %", "Скорость вентилятора"
        ))

    st.write("Степени принадлежности текущей ситуации")
    deg = current_result["degrees"]
    st.dataframe(
        [
            {"Переменная": "Температура", "Терм": k, "Степень": round(v, 4)}
            for k, v in deg["temperature"].items()
        ] + [
            {"Переменная": "Влажность", "Терм": k, "Степень": round(v, 4)}
            for k, v in deg["humidity"].items()
        ] + [
            {"Переменная": "Скорость", "Терм": k, "Степень": round(v, 4)}
            for k, v in deg["fan"].items()
        ],
        hide_index=True,
        width="stretch",
    )

with tab2:
    left, right = st.columns([1.15, 0.85])
    with left:
        active_rows = [row for row in current_result["rule_rows"] if row["Активация"] > 0.001]
        st.write("Активные правила для текущей ситуации")
        st.dataframe(active_rows, hide_index=True, width="stretch")
    with right:
        st.pyplot(plot_delta_output(
            current_result["x_delta"], current_result["delta_curves"],
            current_result["aggregated"], current_result["delta"],
        ))
        st.metric("Рекомендуемое изменение скорости", f"{current_result['delta']:+.1f} п.п.")
        st.write(f"Действие: **{current_result['action']}**")

with tab3:
    st.write("Текущие параметры функций принадлежности")
    st.dataframe(params_to_rows(st.session_state.params), hide_index=True, width="stretch")

    st.write("Веса правил")
    st.dataframe(
        [
            {
                "Правило": r["id"],
                "Условие": f'{r["temperature"]} ∧ {r["humidity"]} ∧ V={r["fan"]}',
                "Действие": r["action"],
                "Вес": round(r["weight"], 3),
            }
            for r in st.session_state.rules
        ],
        hide_index=True,
        width="stretch",
    )

with tab4:
    hleft, hright = st.columns([1.1, 0.9])
    with hleft:
        st.write("Накопленные наблюдения")
        st.dataframe(st.session_state.observations, hide_index=True, width="stretch")
    with hright:
        st.pyplot(plot_success_history(st.session_state.success_history))
        if st.session_state.success_history:
            st.metric("Средняя успешность", f"{np.mean(st.session_state.success_history):.0%}")
        else:
            st.metric("Средняя успешность", "—")

with tab5:
    st.markdown(
        """
        **Что изменила новая версия модели**

        В исходной демонстрации параметры функций принадлежности задавались вручную. В адаптивной версии пользователь не обязан знать, где начинается «жарко» или какая скорость вентилятора является средней. Он сообщает только субъективное состояние: «комфортно», «жарко», «очень жарко», «душно», «очень душно», «холодно», «очень холодно», «сильно дует».

        Оценка текущего состояния используется для настройки функций принадлежности. Например, если при некоторой температуре пользователь выбирает «жарко», переход терма «жарко» постепенно смещается к этой области. Если пользователь выбирает «комфортно», уточняются термы «комфортно», «норма» и допустимая область скорости вентилятора.

        После действия системы пользователь оценивает результат. Если стало комфортно, система не усиливает правило на дальнейшее увеличение скорости, а запоминает текущий режим как подходящий и усиливает действие «оставить». После действия используется двухэтапная обратная связь. Сначала пользователь сообщает общий результат: стало комфортно, стало лучше с остаточной проблемой, без изменений или стало хуже. Уточнение проблемы требуется только в двух последних содержательных случаях: когда проблема осталась или состояние ухудшилось. Если после действия всё ещё жарко или душно, усиливаются правила на увеличение. Если стало холодно или слишком сильно дует, усиливаются правила на уменьшение.

        Параметр «скорость обучения» регулирует, насколько быстро модель меняет параметры. Для реальной эксплуатации он должен быть небольшим, чтобы единичная случайная оценка не разрушала модель. Для демонстрации на защите его можно увеличить, чтобы эффект адаптации стал заметен за несколько наблюдений.
        """
    )
