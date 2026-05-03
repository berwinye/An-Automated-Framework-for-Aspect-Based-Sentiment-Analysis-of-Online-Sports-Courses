import json
import re
from pathlib import Path


def normalize_text(text: str) -> str:
    text = str(text).replace("\u3000", " ").replace("\xa0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def pipe1_read_data(input_folder: str) -> dict:
    """
    读取 input_folder 中所有 JSONL 文件，返回 {filename_stem: [records]} 的字典。
    每条记录包含: row_id, time, user, raw_content, cleaned_text, mark, length
    """
    folder = Path(input_folder)
    result = {}

    for jsonl_file in sorted(folder.glob("*.jsonl")):
        if jsonl_file.name.startswith("._"):  # macOS 资源分叉文件，跳过
            continue
        stem = jsonl_file.stem
        records = []

        # 尝试多种编码，应对不同来源的 JSONL 文件
        encoding_used = "utf-8"
        for enc in ("utf-8", "utf-8-sig", "gbk", "gb2312"):
            try:
                with open(jsonl_file, "r", encoding=enc) as f:
                    f.read(4096)
                encoding_used = enc
                break
            except UnicodeDecodeError:
                continue
        else:
            encoding_used = "utf-8"
            print(f"[WARN] {jsonl_file.name}: 无法确定编码，回退到 utf-8 替换模式")

        print(f"[pipe1] {jsonl_file.name}: 使用编码 {encoding_used}")
        with open(jsonl_file, "r", encoding=encoding_used, errors="replace") as f:
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except Exception as e:
                    print(f"[WARN] {jsonl_file.name} 第 {idx} 行解析失败: {e}")
                    continue

                content = normalize_text(data.get("content", ""))
                mark = data.get("mark", None)
                try:
                    mark_int = int(float(mark)) if mark is not None else None
                except Exception:
                    mark_int = None

                records.append({
                    "row_id": idx,
                    "time": data.get("time"),
                    "user": data.get("user"),
                    "raw_content": data.get("content", ""),
                    "cleaned_text": content,
                    "mark": mark_int,
                    "length": len(content),
                })

        print(f"[pipe1] 读取 {jsonl_file.name}: {len(records)} 条记录")
        result[stem] = records

    return result


if __name__ == "__main__":
    data = pipe1_read_data("student_review")
    for stem, records in data.items():
        print(f"{stem}: {len(records)} 条")
        if records:
            print(f"  示例: {records[0]}")
