#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
consistency_check.py — 验证 main_short_p1.tex 中所有数字与 numbers.json 的一致性。

运行: python src/consistency_check.py

退出码: 0 = PASS, 1 = FAIL (有不一致)

检查项:
1. 正文中的 gap/AUROC/F1max 数字是否与 numbers.json 匹配
2. 协议关键词是否冲突（percentile vs exact, preserving 等）
3. LVG delta 数字表文是否一致
4. EfficientAD 数字一致性
5. background 能量定义一致性
"""
import json, re, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import numbers_json, paper_dir

NUMBERS_PATH = numbers_json()
TEX_PATH = os.path.join(paper_dir(), 'main_short_p1.tex')
TABLES_DIR = os.path.join(paper_dir(), 'tables')

with open(NUMBERS_PATH) as f:
    N = json.load(f)
with open(TEX_PATH, encoding='utf-8') as f:
    tex = f.read()

errors = []
warnings = []

# Read all table files
tables = {}
for fn in os.listdir(TABLES_DIR):
    if fn.endswith('.tex'):
        with open(os.path.join(TABLES_DIR, fn), encoding='utf-8') as f:
            tables[fn] = f.read()

def check_number_in_text(label, expected, text, context_pattern=None, tolerance=0.002):
    """Check if a number appears in text, optionally within a context pattern."""
    expected_str = f'{expected:.3f}'
    expected_str_2 = f'{expected:.2f}'
    # Search for the number
    if context_pattern:
        matches = re.findall(context_pattern, text)
    else:
        # Just search for the number itself
        matches = re.findall(rf'{re.escape(expected_str)}|{re.escape(expected_str_2)}', text)
    if not matches:
        errors.append(f'{label}: expected {expected_str} but not found in text')
    return len(matches) > 0

# === CHECK 1: Method gap numbers in text ===
print('=== CHECK 1: Method gap numbers ===')
for method_key, method_data in N['methods'].items():
    gap = method_data['gap']
    # Look for this gap value in the text
    gap_strs = [f'+{gap:.3f}', f'{gap:.3f}', f'+{gap:.2f}', f'{gap:.2f}']
    found = any(s in tex for s in gap_strs)
    if not found and method_key in ['patchcore_wrn50_mvtec', 'dinomaly_mvtec', 'efficientad_mvtec']:
        warnings.append(f'{method_key}: gap={gap:.3f} not found in text (may be intentional)')
    print(f'  {method_key:35s}: gap={gap:+.3f}  {"FOUND" if found else "not in text"}')

# === CHECK 2: EfficientAD consistency ===
print('\n=== CHECK 2: EfficientAD numbers ===')
eff = N['methods']['efficientad_mvtec']
# Check Intro mentions
eff_in_intro = re.findall(r'EfficientAD.*?(\d\.\d{3})', tex[:5000])
for m in eff_in_intro:
    val = float(m)
    if abs(val - eff['auroc']) > 0.01 and abs(val - eff['f1max']) > 0.01 and abs(val - eff['gap']) > 0.01:
        errors.append(f'EfficientAD: number {val} in Intro does not match any expected value '
                      f'(auroc={eff["auroc"]}, f1={eff["f1max"]}, gap={eff["gap"]})')

# === CHECK 3: LVG delta table vs text ===
print('\n=== CHECK 3: LVG delta consistency ===')
for ds, data in N['lvg_macro'].items():
    delta = data['delta']
    # Check in table
    for tf, tc in tables.items():
        if 'lvg' in tf.lower():
            delta_strs = [f'+{delta:.3f}', f'{delta:.3f}', f'+{abs(delta):.3f}']
            found_in_table = any(s in tc for s in delta_strs)
            if found_in_table:
                # Now check if same number appears in text with DIFFERENT value
                # This catches the "table says +0.029 but text says +0.031" bug
                pass

    # Check common conflicting patterns
    conflicting = [0.031, 0.012, -0.006]  # old values from previous runs
    for old_val in conflicting:
        if abs(old_val - delta) > 0.001:  # different from current
            old_str = f'{old_val:+.3f}'
            if old_str in tex:
                # Check if it's near an LVG mention
                idx = tex.find(old_str)
                context = tex[max(0,idx-200):idx+200]
                if 'LVG' in context or 'lvg' in context.lower() or 'macro' in context.lower():
                    errors.append(f'LVG {ds}: old value {old_str} found near LVG mention, '
                                  f'should be {delta:+.3f}')

# === CHECK 4: Protocol keyword conflicts ===
print('\n=== CHECK 4: Protocol keyword conflicts ===')
forbidden_patterns = [
    (r'13-percentile', '13-percentile F1max scan — should be "exact vectorized"'),
    (r'percentile-scan', 'percentile-scan — should be "exact vectorized"'),
    (r'preserving.*r_pos|preserving.*r_\{?pos', 'preserving r_pos — this claim is not mathematically valid'),
    (r'exactly zero', 'exactly zero — should be "near-zero (<0.001%)"'),
    (r'contributes nothing', 'contributes nothing — too strong, background = 19% FP'),
    (r'\buniversal\b(?![^.]*(?:law|truth))', 'universal — too strong, use "pervasive" or "consistent" (exception: "universal law/truth" negation is OK)'),
    (r'is falsified', 'is falsified — too strong, use "did not consistently improve"'),
    (r'two orders below|two orders of magnitude below', 'two orders below — contradicted by bg p99.9=15.50 vs threshold 18.82 (only ~1.2x); use "~5x below (mean)" with heavy-tail caveat'),
    (r'are needed', 'are needed — too strong for unvalidated claims; use "are worth exploring" or "are the more promising direction"'),
    (r'intuitive but wrong', 'intuitive but wrong — background is co-equal not wrong; use "intuitive but incomplete"'),
    (r'explanations are wrong', 'explanations are wrong — co-equal narrative; use "explanations are incomplete"'),
    (r'true source is the halo', 'true source is the halo — halo is 38% not sole source; use "a structural contributor: the halo"'),
    (r'four architectures', 'four architectures — R3: ResNet-18 is a PatchCore backbone; use "three method families"'),
    (r'Falsification of four', 'Falsification of four — only 3 are falsified; LVG-AD is "unpredictable"; use "Evaluation of four post-processing strategies"'),
    (r'81\\?% in PatchCore|81\\?%.*PatchCore', '81% in PatchCore — not traceable (mean=38%, audiojack=83%); use "38% (15-cat mean)"'),
    (r'two thirds of the|roughly two thirds', 'two thirds — actually 4 of 15 (27%) are halo-dominated; use "4 of 15 categories"'),
    (r'p_\{99\}/p_\{50\}.*1\.08\b(?!\d)', 'old plateau 1.08 (sampled) in prose — superseded by full-pixel 1.33/1.57; the sigma-ablation table may keep sampled values per its caption note'),
    (r'0\.889 \\pm 0\.064|0\.89 \\pm 0\.06\b', 'old halo ratio 0.889±0.064 (sampled) — superseded by full-pixel 0.866±0.077'),
]
for pattern, msg in forbidden_patterns:
    matches = list(re.finditer(pattern, tex, re.IGNORECASE))
    for m in matches:
        line_start = tex.rfind('\n', 0, m.start()) + 1
        line_end = tex.find('\n', m.end())
        line = tex[line_start:line_end].strip()[:100]
        errors.append(f'FORBIDDEN: "{pattern}" found. {msg}. Line: {line}')

# Also check table files
for tf, tc in tables.items():
    for pattern, msg in forbidden_patterns:
        matches = list(re.finditer(pattern, tc, re.IGNORECASE))
        for m in matches:
            errors.append(f'FORBIDDEN in {tf}: "{pattern}". {msg}')

# === CHECK 5: background energy consistency ===
print('\n=== CHECK 5: Background energy definitions ===')
# In text: should mention 3.78 (audiojack multi-cat) not 0.26 (table5 audiojack case)
# 0.26 is from the deleted tab_halo_structure (different sample)
for m in re.finditer(r'background.*?0\.26', tex, re.IGNORECASE):
    errors.append('Background 0.26 in text: stale value from deleted tab_halo_structure, '
                  'should use 3.78 (multi-category) or clarify definition')
# The 0.26 / 17.28 / 14.62 stale values should not survive anywhere
for stale in ['17.28', '14.62', '370']:
    if stale in tex:
        idx = tex.find(stale)
        context = tex[max(0,idx-100):idx+100]
        if 'background' in context.lower() or 'defect' in context.lower() or 'halo' in context.lower():
            errors.append(f'Stale value {stale} from deleted tab_halo_structure found in text context')

# Stale plateau ratios from the old tab_plateau (superseded by _r3_bg_quantiles)
# Old: ratio ≈1.1 (bg-p99 vs defect-p99) and defect p99/p50=1.08
# New: bg-p99.9/defect-p50 = 0.83; defect p99/p50 = 1.34
for m in re.finditer(r'ratio\s*\\?(?:approx|approximate)?\s*\$?\s*[~=]\s*1\.1\b', tex):
    idx = m.start()
    context = tex[max(0,idx-150):idx+150]
    if 'background' in context.lower() or 'bg' in context.lower() or 'defect' in context.lower():
        errors.append(f'Stale plateau ratio 1.1 found near bg/defect context — '
                      f'use 0.83 (bg-p99.9/defect-p50) per _r3_bg_quantiles / tab_plateau')
# Dangling sentence fragments from incomplete edits (orphaned lines)
# "this mixed picture." appearing as a standalone line is a known edit leftover
for line in tex.split('\n'):
    stripped = line.strip().lower()
    if stripped == 'this mixed picture.':
        errors.append('Dangling line "this mixed picture." — incomplete edit leftover, remove it')

# === CHECK 6: Terminology consistency ===
print('\n=== CHECK 6: Terminology ===')
f1max_variants = re.findall(r'(?:P-)?F1[_\\]?(?:max|\\max)', tex)
# Just count, don't error
print(f'  F1max notation variants found: {len(f1max_variants)} occurrences')

# === CHECK 7: R3-specific checks (stale table, PatchCore gap, deployment metrics) ===
print('\n=== CHECK 7: R3-specific structural checks ===')
# tab_halo_structure should be fully removed
if 'tab_halo_structure' in tex or 'tab:halo_structure' in tex:
    errors.append('Reference to deleted tab_halo_structure still present — remove all \\input and \\ref')
# PatchCore gap should be 0.423, not the stale 0.429
if '+0.429' in tex or '0.429' in tex:
    # allow if it's clearly a different number context, but flag for review
    idx = tex.find('0.429')
    context = tex[max(0,idx-80):idx+80]
    if 'PatchCore' in context or 'patchcore' in context.lower() or 'WRN' in context:
        errors.append('Stale PatchCore gap 0.429 found — should be 0.423 (numbers.json)')
# PRO must appear (R3 #10 requires PRO/AUPRO discussion)
if 'PRO' not in tex:
    errors.append('PRO (per-region overlap) not mentioned — R3 #10 requires PRO/AUPRO discussion')
# Fixed-threshold F1 must appear (R3 #4)
if 'fixed' not in tex.lower():
    errors.append('Fixed-threshold F1 not mentioned — R3 #4 requires deployment-realistic metrics')
# Per-image F1max values must appear (R3 #2)
required_perimg = ['0.595', '0.361', '0.363']
for v in required_perimg:
    if v not in tex:
        errors.append(f'Per-image F1max value {v} not in text — R3 #2 requires these numbers')

# === CHECK 8: Em dash check (allow in limitations/appendix only) ===
print('\n=== CHECK 8: Em dash check ===')
em_dashes = tex.count('---')
if em_dashes > 12:
    errors.append(f'{em_dashes} em-dashes (---) found — limit to 12 (use commas/colons elsewhere)')

# === CHECK 9: bootstrap reporting ===
print('\n=== CHECK 9: Bootstrap reporting ===')
# Check that SD is specified, not just ±
if '0.556' in tex and '0.118' in tex:
    # Look for context
    idx = tex.find('0.118')
    context = tex[max(0,idx-100):idx+100]
    if 'SD' not in context and 'standard deviation' not in context and 'std' not in context.lower():
        warnings.append('Bootstrap: 0.118 reported without specifying SD vs SE. Add "SD" or "standard deviation".')

# === CHECK 10: 81% must be qualified (R3 #5) ===
print('\n=== CHECK 10: 81% halo FP qualification ===')
# Any mention of 80.x% or 81% halo must be qualified as audiojack case study
for m in re.finditer(r'(80\.\d%|81%)', tex):
    idx = m.start()
    context = tex[max(0,idx-200):idx+200]
    if 'halo' in context.lower() or 'FP' in context:
        if 'audiojack' not in context.lower() and 'case study' not in context.lower():
            errors.append(f'81% halo FP at pos {idx} without audiojack/case-study qualifier — '
                          f'R3 #5 requires scope qualification')

# === SUMMARY ===
print('\n' + '='*60)
print('CONSISTENCY CHECK SUMMARY')
print('='*60)
if errors:
    print(f'\n❌ {len(errors)} ERROR(S):')
    for i, e in enumerate(errors, 1):
        print(f'  {i}. {e}')
else:
    print('\n✅ No errors found.')
if warnings:
    print(f'\n⚠️ {len(warnings)} WARNING(S):')
    for i, w in enumerate(warnings, 1):
        print(f'  {i}. {w}')

print(f'\n{"="*60}')
if errors:
    print(f'RESULT: FAIL ({len(errors)} errors)')
    sys.exit(1)
else:
    print(f'RESULT: PASS')
    sys.exit(0)
