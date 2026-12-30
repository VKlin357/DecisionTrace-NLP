"""Проверка состава модулей без загрузки данных, выполнения кода и доступа к сети."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "tools/modules.json").read_text(encoding="utf-8"))
    modules = manifest["modules"]
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=modules, help="Проверить только один модуль")
    parser.add_argument("--exact", action="store_true", help="Требовать совпадения с исходной версией")
    args = parser.parse_args()
    failed = False
    for login, module in modules.items():
        if args.module and login != args.module:
            continue
        missing, changed = [], []
        for name, digest in module["files"].items():
            path = ROOT / name
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                missing.append(name)
            elif sha256(path.read_bytes()).hexdigest() != digest:
                changed.append(name)
        size = len(module["files"])
        print(f"{login} · {module['title']} — {size - len(missing)}/{size} файлов")
        if missing:
            failed = True
            print("  Отсутствуют —", ", ".join(missing))
        if changed:
            failed = failed or args.exact
            print("  Отличаются от исходной версии —", ", ".join(changed))
    for folder in ("files", "published"):
        if (ROOT / folder).is_dir():
            print(f"Лишняя папка {folder}. В корень нужно добавить только содержимое files.")
            failed = True
    if not failed:
        print("Все запрошенные файлы на месте.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
