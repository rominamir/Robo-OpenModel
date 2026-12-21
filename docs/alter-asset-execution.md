# ALTER native inputs and independent development adapter check

The robot checkpoint source is [LeRobot π₀.₅ v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044/tree/7152f13e34c6c115d808aea0e5d08aca74eac14b). The ALTER inputs come from the [pinned author release](https://huggingface.co/datasets/lzrbit/ALTER/tree/34349f603323864809f3b44d037432250d21ef9c). The model card specifies the Gemma license. The release card specifies MIT, with third-party licenses applicable to their own assets.

Run `python3 scripts/fetch_alter_assets.py` from the repository root with Requests installed. This retrieves the base, three robot adapters, the practice plan and practice baseline files, ss0 probes and all 630 layout files including the manifest. The manifest covers more than practice. Restrict editor inputs to the permitted practice subset. The downloaded files exclude historical editor transcripts and held-out outcome records. Guard probes combine audit and practice samples, so use only the appropriate role for development.

The downloader checks each LFS SHA-256 or regular Git blob identity, plus byte size. It records a SHA-256 for each local file in `data/alter/asset-manifest.json`. During the first download the large base model was streamed into its temporary file by curl and verified by the Python downloader. The reusable version performs both steps in Python.

Run `python3 scripts/derive_alter_adapters.py` once on a clean runtime directory to localize the adapters. The official metadata utility rewrote twelve files in the copy and its check found zero remaining substitutions. All stored safetensors hashes matched the originals. The provenance file is `data/alter/adapter-derivation.json`. Original artifacts remain separate.

Independent inspection of the three compiled development arms used direct NumPy safetensors reads from the immutable S adapter and each candidate. All 260 tensors per arm matched expectations after grouping by projection suffix, applying the recorded multiplier in float64 and storing float32. All A tensors and both action projections stayed fixed. There were 72 attention, 54 feedforward and 2 time-module B tensors. The original and directly edited Qwen arms selected identical multipliers, producing byte-identical robot adapter files. This observation concerns one constrained development prompt. It supplies no statistical comparison of editor competence.

## Resident-worker requirements

The pinned release inventory contains no filename matching obs64 or hotswap. The upstream worker requires a fixed panel of 64 observations with a verified digest, a baseline action-chunk fingerprint for S and baseline flow-matching probe records. The missing external hot-swap module must supply NOISE, SEED0, load_obs, release, diff and verdict. The worker uses noise index 0 and seeds starting at 10000. It checks separate loads of S, base and resident against switching to S, switching back, disabling the adapter and zeroing LoRA B. A new practice-only panel needs its own registration and fingerprints. Running independent fresh loads avoids relying on unverified hot swapping for a pilot.

The completed download verified 676 files totaling 10,358,905,077 bytes. The base model weight file SHA-256 is `877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae`.

## Practice asset registration

The updated ALTER baseline configuration pins the actual base, original and localized starting adapter, practice episode plan, published practice records and the adapted simulation environment lock. The local doctor verifies all five groups, with 15 registration and integration issues still open at this point. The separate inventory identifies the simulator assets used in the pilot. These are insufficient to attest to complete LIBERO-PRO coverage or faithful execution of the full original harness. The practice records are distinct from the missing starting-adapter flow-matching probe producer.
