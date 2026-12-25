O=$OPT; $O/fmt/bin/pyink -q --pyink-indentation 2 --line-length 80 "$@"; python $O/quotes.py "$@"
