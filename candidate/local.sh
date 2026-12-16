# Source this file in an isolated subshell after running the stock baselines.
d=$(mktemp -d)
pkg=$(python -c 'import flashinfer,os;print(os.path.dirname(flashinfer.__file__))')
mkdir "$d/flashinfer"
cp "$pkg/"*.py "$d/flashinfer/"
ln -s "$pkg/"*.so "$d/flashinfer/"
(cd "$d"; patch -p2 < "$OLDPWD/candidate/flashinfer-0.1.1.patch")
export PYTHONPATH="$d:${PYTHONPATH:-}"
