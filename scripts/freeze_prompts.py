#!/usr/bin/env python3
"""Write prompts/MANIFEST.json: the SHA-256 of every prompt file plus the vendored
gate's own config digest. Run once before pre-registration; commit the result.

    python scripts/freeze_prompts.py           # write the manifest
    python scripts/freeze_prompts.py --check   # exit 1 if any prompt differs
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import prompts  # noqa: E402

if __name__ == "__main__":
    if "--check" in sys.argv:
        problems = prompts.verify_all()
        if problems:
            print("Prompts differ from prompts/MANIFEST.json:")
            print("\n".join("  " + p for p in problems))
            sys.exit(1)
        print(f"All {len(prompts.prompt_files())} prompt files match the frozen manifest "
              f"(digest {prompts.manifest_digest()}).")
        sys.exit(0)
    manifest = prompts.build_manifest()
    prompts.MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {prompts.MANIFEST.relative_to(prompts.ROOT)} with {len(manifest)} entries "
          f"(digest {prompts.manifest_digest()}).")
