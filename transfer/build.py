"""Bundle the public aggregate diagnostics into one portable offline page."""
from pathlib import Path
import json


def render():
    summary = json.loads(Path("results/transfer/summary.json").read_text())
    for name in summary:
        summary[name].pop("runs")
    template = Path("web/transfer.html").read_text()
    assert template.count("/*RESULTS*/") == 1
    return template.replace("/*RESULTS*/", json.dumps(summary, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c"))


def run_table():
    summary = json.loads(Path("results/transfer/summary.json").read_text())
    lines = ["# Все 38 запусков на H100 NVL", "",
             "[Выводы и методика](TRANSFER.md) · [Результаты в JSON](../results/transfer/summary.json)", "",
             "Клик по имени запуска скачивает сжатый JSON с прогнозами. В столбцах dev и test указаны "
             "верные ответы и общее число строк. Пик памяти и секунды измерены для отдельного процесса. "
             "Четыре процесса делили одну GPU, поэтому суммировать эти времена для оценки аренды нельзя.", "",
             "| Запуск | Эпоха | Dev | Test | Точность, % | Macro-F1, % | ГиБ | Секунды |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for corpus in ("msdc", "rrt", "sts"):
        for key, r in summary[corpus]["runs"].items():
            stats = (r["accuracy"], r["macro_f1"], r["peak_bytes"]/2**30, r["seconds"])
            lines.append(f'| [{key}](../results/transfer/raw/{key}.json.gz) | {r["selected"]} | '
                         f'{r["dev_correct"]}/{r["dev_n"]} | {r["correct"]}/{r["n"]} | '
                         + " | ".join(f"{n:.2f}".replace(".", ",") for n in stats) + " |")
    return "\n".join(lines) + "\n"


def forest():
    """Common scale in percentage points, starting at zero."""
    msdc = json.loads(Path("results/transfer/summary.json").read_text())["msdc"]
    original = json.loads(Path("results/transfer/original_msdc.json").read_text())
    items = [
        ("Official split vs. Pair", original["by_group"]["C"]),
        ("Held-out pairs vs. Pair", msdc["contrasts"]["pair"]["target"]),
        ("Held-out pairs vs. zero links", msdc["contrasts"]["no_links"]["target"]),
        ("No action markers vs. Pair", msdc["by_endpoints"]["no_action"]["pair"]),
    ]
    lines = [r"\begin{figure}[h]\centering\small\setlength{\unitlength}{1pt}",
             r"\begin{picture}(414,76)"]
    for i in range(4):
        x = 132 + 58*i
        lines.append(rf"\put({x},16){{\color{{slate!30}}\rule{{0.4pt}}{{58pt}}}}")
        lines.append(rf"\put({x},6){{\makebox(0,0){{{i}}}}}")
    for i, (name, stats) in enumerate(items):
        y = 67 - i*14
        point = stats["gain_pp"]
        low, high = stats["ci95_pp"]
        assert 0 < low < point < high <= 3
        lines.append(rf"\put(0,{y}){{\makebox(0,0)[l]{{{name}}}}}")
        lines.append(rf"\put({132+low*58:.2f},{y-0.7}){{\color{{ink}}\rule{{{(high-low)*58:.2f}pt}}{{1.4pt}}}}")
        lines.append(rf"\put({129+point*58:.2f},{y-3}){{\color{{ink}}\rule{{6pt}}{{6pt}}}}")
        lines.append(rf"\put(319,{y}){{\makebox(0,0)[l]{{$+{point:.2f}\ [ {low:.2f}, {high:.2f} ]$}}}}")
    lines += [r"\end{picture}",
              r"\caption{MSDC accuracy gains in percentage points with 95\% intervals by construction target. "
              r"The last row is an exploratory subset of the held-out pairs.}", r"\end{figure}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("transfer.html").write_text(render(), encoding="utf-8")
    Path("docs/TRANSFER_RUNS.md").write_text(run_table(), encoding="utf-8")
    Path("report/transferplot.tex").write_text(forest(), encoding="utf-8")
