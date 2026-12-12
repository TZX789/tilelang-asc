#!/usr/bin/env bash
# Stage the compact reports and generated sources from one probe_mfu.py run.
set -euo pipefail

dry_run=false
if [[ ${1-} == --dry-run ]]; then
    dry_run=true
    shift
fi
run=${1-mfu80-r9}
if (( $# > 1 )) || [[ ! $run =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
    printf 'Usage: %s [--dry-run] [RUN_ID]\n' "$0" >&2
    exit 2
fi

unset CDPATH
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/runs"
if [[ ! -d $run || -L $run ]]; then
    printf 'Missing or invalid run directory: %s/%s\n' "$PWD" "$run" >&2
    exit 1
fi
cd -- "$run"

# Only inspect the runner's output locations. A matching filename in a
# profiler dump, backup or unrelated variant must not enter the index.
if [[ $run == mfu80-r9 ]]; then
    variants=(E23 E24A E24B E20A E26)
elif [[ $run == mfu80-r8 ]]; then
    variants=(E20A E22 E23)
elif [[ $run == mfu80-r7 ]]; then
    variants=(E8 E20A E20B)
else
    variants=(.)  # Standalone captures put trace files at the run root.
    for dir in control E[0-9]*; do
        [[ $dir == control || $dir =~ ^E[0-9]+([A-Z][0-9]*)?$ ]] || continue
        [[ -d $dir && ! -L $dir ]] && variants+=("$dir")
    done
fi

files=()
for name in summary.txt per_core.csv trace.json.gz waits.json waits.md kernel.asc tl_kernel.asc; do
    found=false
    case $name in
        summary.txt|per_core.csv) dirs=(.) ;;
        *) dirs=("${variants[@]}") ;;
    esac
    for dir in "${dirs[@]}"; do
        path="$dir/$name"
        [[ -f $path && ! -L $path && ! -L $dir ]] || continue
        if [[ $name == trace.json.gz ]]; then
            gzip --test -- "$path"
            raw=$(git hash-object --no-filters -- "$path")
            filtered=$(git hash-object --path="$path" -- "$path")
            if [[ $raw != "$filtered" ]]; then
                printf 'Git would change %s. Check the trace.json.gz binary rule in .gitattributes.\n' "$path" >&2
                exit 1
            fi
        fi
        files+=("$path")
        found=true
    done
    if [[ $found == false ]]; then
        printf 'Warning: %s missing from %s\n' "$name" "$run" >&2
    fi
done

if (( ${#files[@]} == 0 )); then
    printf 'No result files to stage.\n' >&2
    exit 1
fi
printf '%s\n' "${files[@]}"
if [[ $dry_run == false ]]; then
    git --literal-pathspecs add --force -- "${files[@]}"
    printf 'Staged results from %s (%d files selected).\n' "$run" "${#files[@]}"
fi
