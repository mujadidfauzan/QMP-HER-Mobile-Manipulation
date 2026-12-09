# Mobile QMP-HER di ManipulaTHOR

Implementasi Phase 0–4B untuk Mobile Pick-and-Place berbasis state simulator. Phase 4A melatih primitive Navigation dan Phase 4B melatih primitive Stationary Reaching. Keduanya memakai subset dari action space diskret yang juga digunakan Mobile Pick-and-Place. Task placement memerlukan pickup dan release eksplisit, posisi tujuan yang sesuai, serta stabilitas pada support yang benar.

## Phase 0 dan keputusan implementasi

- QMP menggunakan Q-function tugas yang sedang diselesaikan untuk memilih usulan behavior policy. QMP-HER memakai primitive yang dipelajari sebelumnya untuk eksplorasi dan memakai HER pada replay. Baseline Phase 3 mengimplementasikan SAC-Discrete dengan dan tanpa HER. Perbandingan actor target dan primitive beku dimulai pada fase berikutnya. [QMP](https://arxiv.org/abs/2302.00671) · [QMP-HER](https://arxiv.org/abs/2310.01827v2) · [HER](https://arxiv.org/abs/1707.01495) · [SAC-Discrete](https://arxiv.org/abs/1910.07207)
- Task ini terinspirasi ArmPointNav dengan kontrak sukses placement sendiri. Fixture pilot di `FloorPlan1` memakai apel dan dua countertop. Split train, validation, dan test di manifest sengaja kosong sampai episode tambahannya dikualifikasi. Observasi privileged mencakup pose, status objek, dan sampel lokal dari grid posisi base yang dapat dicapai saat reset. Observasi ini belum mengukur collision clearance dinamis untuk muatan. [ManipulaTHOR](https://arxiv.org/abs/2104.11213) · [API ManipulaTHOR](https://ai2thor.allenai.org/manipulathor/documentation/)
- Build Unity dikunci pada `f0825767cd50d69f666c7f282e54abfe58f1e917` dan paket AI2-THOR pada 5.0.0. Pada build lokal, perubahan skala arm base 0–1 memberi rentang 0,451–1,801 m. Satu aksi release yang berhasil mencakup 20 sample settling dengan interval simulasi 0,1 s. Cek stabilitas memakai support yang sama, posisi dan rotasi antar-sample, serta flag `isMoving`. Log mencatat keputusan RL dan panggilan simulator secara terpisah.
- Timeout adalah limit eksternal sehingga target SAC tetap bootstrap dari observasi terakhir yang sebenarnya. Kegagalan fisik irrecoverable memiliki biaya absorbing `-1 / (1 - gamma)`. Future HER hanya mengambil state dalam episode yang sama. Validitas release berasal dari state transisi aktual. Varian placement-aware hanya menambahkan syarat valid placement pada sumber hindsight goal. [Terminasi dan truncation Gymnasium](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- Audit lisensi repo referensi mencatat Apache-2.0 untuk kode AI2-THOR dan MIT untuk kode ManipulaTHOR serta QMP-HER. Implementasi baseline ditulis berdasarkan paper dan API. Paket proyek memakai simulator dari instalasi atau cache pengguna. Redistribusi aset dan data benchmark memerlukan pemeriksaan sumbernya masing-masing. [AI2-THOR](https://github.com/allenai/ai2thor/blob/main/LICENSE) · [ManipulaTHOR](https://github.com/allenai/manipulathor/blob/4562eb8c2f67ff67e5b9ba3930da84b6023a58a4/LICENSE) · [QMP-HER](https://github.com/franroldans/qmp-her/blob/494224c6a8021038d9b398ed78da40c3c0da2649/LICENSE)

## Jalankan dari root proyek

Perintah berikut memakai `.venv` proyek dan source tree. Setup lokal telah diuji dengan Python 3.10, Gymnasium 1.3.0, NumPy 2.2.6, dan PyTorch 2.6.0 CPU. PyTorch dan dependensi yang kurang dipakai ulang dari instalasi lokal melalui hard link.

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m unittest discover -s tests -v
RUN_THOR=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m mobile_qmp_her.scripted_demo --output runs/placement-trajectory.json
.venv/bin/python -m mobile_qmp_her.train --config configs/phase3-local.json --output runs/toy-baseline
.venv/bin/python -m mobile_qmp_her.evaluate runs/toy-baseline/checkpoint.pt --episodes 40
```

Bandingkan baseline tanpa HER dengan menambahkan `--method M0` dan memakai direktori output baru. Untuk pilot placement singkat di CPU, gunakan perintah berikut.

```bash
.venv/bin/python -m mobile_qmp_her.train --task placement --num-envs 2 --steps 96 \
  --horizon 12 --warmup 24 --batch-size 16 --utd 0.25 --output runs/placement-pilot
```

Collector membuka Unity per worker secara bergelombang lalu menjalankan langkah batch secara sinkron. Trajektori tetap terpisah per worker, termasuk state akhir sebelum reset. Kegagalan komunikasi menghentikan run dan dilaporkan terpisah dari kegagalan tugas. Checkpoint mendukung evaluasi dan menyimpan optimizer serta RNG. Resume persis dengan state Unity dan isi replay masih di luar implementasi ini.

### Hasil pilot lokal

- Rollout terprogram berhasil melepaskan apel di countertop tujuan dalam 33 aksi policy dan 53 panggilan simulator selama rollout. [Trajektori](runs/phase1-scripted-trace.json)
- SAC-Discrete + HER menjalankan 1.600 transisi toy dan 381 update. Actor dari checkpoint mencapai sukses pada 40 dari 40 episode evaluasi toy. [Log training](runs/phase3-toy-final/progress.jsonl) · [Evaluasi](runs/phase3-toy-final/eval.json)
- Dua instance Unity mengumpulkan 192 transisi placement dan menjalankan 24 update SAC. Pilot ini menghasilkan nol placement sukses dan nol hindsight reward positif. [Log training](runs/phase3-thor-placement-final/progress.jsonl)

## PC remote

Profil [phase3-remote.json](configs/phase3-remote.json) memakai CUDA, backend `headless`, dan 16 worker untuk observasi berbasis metadata. Pada pilot RTX 3050, 16 dan 32 worker masing-masing menyelesaikan 12.800 transisi dan 2.400 update SAC, dengan throughput 311,0 dan 309,7 langkah per detik. Gunakan 16 worker untuk uji stabilitas berdurasi lebih panjang dan catat RAM, swap, VRAM, serta throughput setelah warm-up.

Di PC remote, aktifkan env `qmp-her` dan jalankan perintah berikut dari root repo.

```bash
python -m mobile_qmp_her.train --config configs/phase3-remote.json --output runs/remote-pilot-16
```

Jumlah environment dapat diatur lewat `--num-envs`. Gunakan `--backend cloud` jika eksperimen memerlukan rendering dan verifikasi ulang throughput untuk konfigurasi sensornya. [CloudRendering AI2-THOR](https://ai2thor.allenai.org/ithor/documentation/#headless-setup)

Setiap run menyimpan konfigurasi dan versi paket di `run.json`, metrik agregat di `progress.jsonl`, metrik episode di `episodes.jsonl`, dan checkpoint di `checkpoint.pt`. Untuk placement, log juga mencatat langkah pickup, release, valid placement, perpindahan objek, dan statistik hindsight. Metrik pilot memverifikasi pipeline. Klaim sample efficiency memerlukan perbandingan seed dan evaluasi held-out pada fase eksperimen.

## Phase 4A dan 4B

- **4A Navigation** memakai aksi gerak maju, mundur, dan rotasi base. Goal adalah posisi world `(x, z)` dan yaw, dengan toleransi 0,20 m dan 15°. Observasi menyertakan sampel clearance lokal dari grid yang terjangkau.
- **4B Stationary Reaching** memakai aksi wrist dan arm lift dengan base diam. Goal adalah posisi wrist world `(x, y, z)` dengan toleransi 0,05 m. Episode memakai beberapa tinggi awal arm lift.

[Manifest Phase 4](manifests/phase4-primitives.json) memisahkan scene train `FloorPlan1–6`, validation `FloorPlan21–22`, dan test `FloorPlan26–27`. Setiap scene berisi 12 skenario per primitive. Urutan aksi referensi mereproduksi keberhasilan di Unity dan hanya dipakai untuk verifikasi manifest. Kedua actor belajar dari pengalaman yang dikumpulkan SAC + HER.

Jalankan kedua eksperimen secara berurutan dari root repo di PC remote. Masing-masing memakai 16 worker headless dan CUDA untuk learner. Budget awalnya 600.000 transisi per primitive.

```bash
conda activate qmp-her
export PYTHONPATH="$PWD/src"
python -m mobile_qmp_her.train --config configs/phase4a-navigation.json --output runs/phase4a-nav-seed11
python -m mobile_qmp_her.train --config configs/phase4b-reaching.json --output runs/phase4b-reach-seed11
```

Trainer menjeda collector untuk mengevaluasi actor secara greedy pada seluruh skenario validation setiap 50.000 transisi dan di akhir run. Evaluasi memakai satu instance Unity sementara. `validation.jsonl` berisi success rate, timeout, action failure, collision, panjang lintasan, dan error akhir per skenario. `best-actor.pt` berisi actor terpilih berdasarkan success rate, dengan mean return, jumlah collision, dan error posisi sebagai pemecah seri. `checkpoint.pt` menyimpan learner di akhir run. Target awal sebelum membekukan actor untuk eksperimen berikutnya adalah minimal 90% sukses di validation. Gunakan split test untuk pelaporan setelah pemilihan actor.

```bash
python -m mobile_qmp_her.evaluate runs/phase4a-nav-seed11/best-actor.pt \
  --split test --all-scenarios --output runs/phase4a-nav-seed11/test.json
python -m mobile_qmp_her.evaluate runs/phase4b-reach-seed11/best-actor.pt \
  --split test --all-scenarios --output runs/phase4b-reach-seed11/test.json
```

Untuk memutar ulang semua skenario referensi di Unity headless, jalankan `python -m mobile_qmp_her.qualify_primitives manifests/phase4-primitives.json --verify`. Integrasi Q-switch dan pengujian primitive saat membawa objek ada pada fase berikutnya.
