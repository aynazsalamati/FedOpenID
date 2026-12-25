from pathlib import Path
import ast
import shutil

path = Path(__file__).resolve().parent / 'train_baseline.py'
if not path.exists():
    raise SystemExit('Place this patch beside train_baseline.py and run it again.')
text = path.read_text(encoding='utf-8-sig')
if '# FOLDER_LABEL_SUPPORT_V1' in text:
    print('Patch already applied. You can run training now.')
    raise SystemExit(0)
replacements = [
    ("if s in ('benign','benigntraffic'): return 'Benign'",
     "if s in ('benign','benigntraffic','benignfinal'): return 'Benign'"),
    ("    if a.label_column not in first: raise ValueError(f'Label column missing. Available: {list(first.columns)}')",
     """    # FOLDER_LABEL_SUPPORT_V1
    if a.label_column not in first:
        for source_path in files:
            family(source_path.parent.name)
        print('No label column in first CSV. Using recognized parent-folder labels when missing.', flush=True)"""),
    ("            block=clean_columns(block)\n            missing=set(features+[a.label_column])-set(block.columns)",
     """            block=clean_columns(block)
            if a.label_column not in block.columns:
                folder_label = path.parent.name
                family(folder_label)
                block[a.label_column] = folder_label
            missing=set(features+[a.label_column])-set(block.columns)"""),
    ("    for path in files:\n        offset=0",
     "    for file_number, path in enumerate(files, 1):\n        print(f'[{file_number}/{len(files)}] Reading {path.parent.name}/{path.name}', flush=True)\n        offset=0")
]
for old,new in replacements:
    if text.count(old)!=1:
        raise SystemExit('Expected code was not found exactly once. Nothing was changed. Upload train_baseline.py for a matching patch.')
    text=text.replace(old,new,1)
ast.parse(text)
backup=path.with_name('train_baseline.before_folder_labels.py.bak')
if backup.exists():
    raise SystemExit('Backup already exists; no changes made. Check files before proceeding.')
shutil.copy2(path,backup)
path.write_text(text,encoding='utf-8')
print('Patch applied successfully. Original script backed up; dataset files unchanged.')
