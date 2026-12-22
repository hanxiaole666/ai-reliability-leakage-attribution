# Manual GitHub upload checklist

Target repository: `https://github.com/hanxiaole666/ai-reliability-leakage-attribution.git`

- [ ] No `submission/` directory.
- [ ] No raw 658 MB Elliptic features, 88+ GB background graphs or `.npy` embeddings.
- [ ] `src/`, `tests/`, `configs/`, top-level scripts and result CSV/JSON are present.
- [ ] `check_front_page.py` passes and `verify_consistency.py` reports 0 unescaped percent signs.
- [ ] `python -m pytest tests -q` passes.
- [ ] `python verify_consistency.py --runs runs_elliptic` reports `submission_ready: true`.

Suggested commands:

```
git clone https://github.com/hanxiaole666/ai-reliability-leakage-attribution.git
cp -r <extracted-zip-contents>/* ai-reliability-leakage-attribution/
cd ai-reliability-leakage-attribution
git add .
git commit -m "Release reproducible AML leakage-attribution audit code and results"
git push origin main
```
