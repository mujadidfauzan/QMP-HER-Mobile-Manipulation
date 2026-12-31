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

## Phase 4 continuous dengan furnitur

Profil continuous memakai SAC dengan actor Gaussian yang dibatasi `tanh`, dua critic yang menerima pasangan state–action, dan temperature entropy yang dipelajari. Profil ini memakai HER (`M1`) secara default. Tambahkan `--method M0` untuk baseline SAC murni pada task dan split yang sama. [Haarnoja et al., SAC Algorithms and Applications](https://arxiv.org/abs/1812.05905) · [SAC di Spinning Up](https://spinningup.openai.com/en/latest/algorithms/sac.html)

- **Navigation** menerima dua angka dalam `[-1, 1]` untuk translasi maju/mundur (maksimal 10 cm) dan rotasi yaw (maksimal 15°). Unity menjalankan rotasi sebelum translasi. Untuk setiap fixture, lintasan langsung memicu tabrakan dengan collider furnitur, sedangkan rute memutar yang disimpan mencapai goal tanpa tabrakan.
- **Stationary Reaching** menerima empat angka dalam `[-1, 1]` untuk delta wrist dalam frame `armBase` dan delta arm lift, maksimal 5 cm per komponen. Base diam. Goal posisi adalah pusat bounding box objek. Episode sukses saat ID objek masuk `arm.pickupableObjects` dalam jangkauan hand sphere Unity beradius **10 cm** dan objek tetap stabil. Objek yang bergeser lebih dari 2 cm, rusak, atau lepas dari support mengakhiri episode dengan failure. [Metadata lengan ManipulaTHOR](https://ai2thor.allenai.org/manipulathor/documentation/#arm-metadata)

Profil Reaching default memakai `phase4-reach-contact.json`, dengan 52 pose train, 9 pose validation, dan 14 pose test yang dikualifikasi untuk jangkauan hand sphere. Training mengumpulkan pengalamannya sendiri dan HER memberi label tersendiri pada goal posisi hipotetis dengan toleransi 5 cm.

```bash
conda activate qmp-her
export PYTHONPATH="$PWD/src"
python -m mobile_qmp_her.train --config configs/phase4a-navigation-continuous.json --output runs/phase4a-nav-dr-seed11 &&
python -m mobile_qmp_her.train --config configs/phase4b-reaching-continuous.json \
  --output "runs/phase4b-reach-contact-seed11-$(date +%Y%m%d-%H%M%S)"
```

Kedua profil remote memakai 16 worker headless. Checkpoint menyimpan konfigurasi reward dari run asalnya. Gunakan `best-actor.pt` dari run hand sphere 10 cm untuk menjalankan evaluator dengan `--split test --all-scenarios`. Integrasi dengan target Mobile Pick-and-Place membutuhkan kontrak aksi yang bisa dipakai bersama oleh target dan primitive.

### Uji reaching, pickup, dan lift

Tambahkan `--pick-lift-height 0.10` untuk mencoba mengangkat objek 10 cm setelah reaching sukses. Actor menggerakkan lengan sampai objek berada dalam jangkauan. Evaluator lalu memerintahkan pickup target dan lift. Evaluasi pickup-lift sukses saat objek masih tercatat di `heldObjects` dan posisi `y` objek naik sesuai target. Ringkasan `pick_lift` melaporkan keberhasilan rangkaian ini pada seluruh episode.

```bash
python -m mobile_qmp_her.evaluate runs/phase4b-reach-contact-seed11/best-actor.pt \
  --split test --all-scenarios --pick-lift-height 0.10
```

Untuk melatih gerakan lift, profil `phase4b-reach-lift.json` memakai pickup otomatis saat target masuk jangkauan. Episode berlanjut setelah pickup dan mendapat reward sukses saat objek masih di tangan dan posisi objek naik 10 cm sejak pickup. Policy mengendalikan gerakan reach dan lift. Gunakan evaluator biasa untuk checkpoint profil ini. Metrik `held_at_end_rate` dan `mean_object_rise_m` dicatat di validasi.

```bash
python -m mobile_qmp_her.train --config configs/phase4b-reach-lift.json \
  --output runs/phase4b-reach-lift-350k-seed11
```

### Uji perpindahan antar-primitive

Evaluator handoff memakai pose awal dari skenario navigation dan pose pendekatan dari skenario reach-and-lift di scene yang sama. Setelah navigation, actor reach-and-lift memakai pose aktual di Unity. Jika lift berhasil, actor navigation mencoba kembali ke pose awal sambil membawa objek. Hasil JSON menunjukkan keberhasilan, error pose, dan aksi gagal pada tiap tahap.

```bash
python -m mobile_qmp_her.evaluate_handoff \
  runs/phase4a-nav-seed11/best-actor.pt \
  runs/phase4b-reach-lift-350k-seed11-20261229-142601/best-actor.pt \
  --split test --nav-scenario-id floorplan26-navigation-01 --scenario-id floorplan26-tabletop-02
```

Tambahkan `--carry-retract-steps 5` untuk menguji lima langkah retraction wrist terprogram sebelum navigation kembali. Persiapan membawa objek tercatat sebagai `carry_preparation` pada JSON.

### Eksperimen reaching dengan ambang posisi 5 cm

Profil `phase4b-reaching-5cm.json` memakai syarat tambahan jarak antarpusat `< 5 cm` dan manifest dengan 17 pose pregrasp. Untuk pilot jarak menengah, `phase4-reach-curriculum.json` menambahkan 17 pose train pada jarak end effector 15–25 cm dengan variasi yaw base. Referensi setiap pose mereproduksi sukses `< 5 cm` tanpa tabrakan atau pergeseran objek yang mengakhiri episode. Sampling mencakup 52 pose normal, 17 pregrasp, dan 17 pose menengah. Pakai split validation normal yang sama selama pilot agar checkpoint 50k–350k bisa dibandingkan langsung dengan run pregrasp.

```bash
python -m mobile_qmp_her.train --config configs/phase4b-reaching-5cm.json \
  --manifest manifests/phase4-reach-curriculum.json --num-envs 16 --startup-batch 2 \
  --steps 350000 --validation-every 50000 --output runs/phase4b-reach-curriculum-350k-seed11
```

Audit pose lama tersimpan di `phase4-reach-validation-audit.json`. Benchmark `phase4-reach-validation-v2.json` memasukkan pengganti yang sudah lolos kualifikasi dan mencatat status verifikasi tiap pose. Evaluasi benchmark ini secara terpisah dari perbandingan pilot pada split lama.

```bash
python -m mobile_qmp_her.evaluate PATH_TO_CHECKPOINT --split validation --all-scenarios \
  --manifest manifests/phase4-reach-validation-v2.json
python -m mobile_qmp_her.qualify_reaching_curriculum verify manifests/phase4-reach-curriculum.json
python -m mobile_qmp_her.qualify_reaching_curriculum verify manifests/phase4-reach-validation-v2.json --validation
```

### Video evaluasi

Dari desktop Linux, jalankan evaluator dengan `--video` untuk menyimpan MP4 dari frame Unity. Gunakan `ffmpeg` dan backend `window` untuk perintah berikut. `--scenario-id` memilih satu skenario, `--video-fps` mengatur kecepatan pemutaran, dan `--camera` menerima koordinat world kamera diikuti titik yang ingin dilihat. Kamera bawaan robot dipakai saat `--camera` tidak diberikan.

```bash
export PYTHONPATH="$PWD/src"
python -m mobile_qmp_her.evaluate runs/phase4a-nav-dr-seed11/best-actor.pt \
  --split test --scenario-id floorplan24-detour-01 --backend window --video-fps 4 \
  --camera 0.645 2.48 1.23 -0.875 0.83 2.75 --video runs/phase4a-nav-dr-seed11/evaluation.mp4
python -m mobile_qmp_her.evaluate runs/phase4b-reach-contact-seed11/best-actor.pt \
  --split test --scenario-id floorplan30-tabletop-01 --backend window --video-fps 1 \
  --camera 1.694 1.99 -0.386 1.694 1.05 1.114 --video runs/phase4b-reach-contact-seed11/evaluation.mp4
```

### Domain randomization

Setiap reset training memilih satu varian pose dari manifest. Seed worker mengendalikan pilihan pose dan pengacakan gain. Manifest seed 403 berisi 58 varian Navigation dan 60 varian Reaching. Rentang di bawah adalah batas proposal. Varian yang masuk manifest harus lolos replay di Unity.

| Parameter | Rentang |
|---|---|
| Pose awal base | Offset world X/Z hingga ±6 cm per sumbu dan yaw ±12° |
| Pose goal Navigation | Offset world X/Z hingga ±8 cm per sumbu dan yaw ±12° |
| Pose objek Reaching | Offset world X/Z hingga ±8 cm per sumbu dan yaw ±35°, dengan objek tetap pada support yang sama |
| Tinggi awal arm lift | Offset hingga ±0,035 pada skala ternormalisasi |
| Gain gerak tiap komponen aksi | Sampel uniform `[0.9, 1.1]` per episode, lalu tetap sampai reset |

Navigation mempertahankan furniture detour pada setiap pose teracak. Reaching menghitung goal dari pose objek yang benar-benar ditempatkan oleh Unity. Validation dan test memakai pose tetap dengan gain 1,0. ID varian dan nilai gain yang dipakai dicatat di `episodes.jsonl`. [AI2-THOR PlaceObjectAtPoint](https://ai2thor.allenai.org/ithor/documentation/interactive-physics/#place-object-at-point)

Gunakan `--action-gain-jitter 0` untuk menguji kontribusi variasi gain pada kumpulan pose yang sama. Gunakan seed yang sama dan direktori output berbeda untuk setiap pasangan run.

```bash
python -m mobile_qmp_her.qualify_continuous manifests/phase4-randomized.json --verify
python -m mobile_qmp_her.randomize_primitives manifests/phase4-continuous.json manifests/phase4-randomized-new.json --seed 404
python -m mobile_qmp_her.qualify_object_contact manifests/phase4-randomized.json manifests/phase4-reach-contact-new.json
python -m mobile_qmp_her.qualify_reaching_starts manifests/phase4-reach-contact.json manifests/phase4-reach-pregrasp-new.json
python -m mobile_qmp_her.qualify_reaching_starts manifests/phase4-reach-pregrasp.json --verify
```

### Membaca output training

Terminal menampilkan progres transisi, throughput, dan ETA. Baris `rollout` merangkum success rate, return, panjang episode, collision, dan timeout pada hingga 100 episode training terakhir. Baris `learner` memuat jumlah update, loss, ukuran replay, proporsi relabel HER dengan reward positif, dan temperature SAC continuous. Baris `validation` memakai actor deterministik pada scene held-out dan menandai kapan `best-actor.pt` disimpan. Format ini mengikuti pemisahan metrik rollout, evaluasi, waktu, dan learner pada SB3. [Stable-Baselines3 Logger](https://stable-baselines3.readthedocs.io/en/master/common/logger.html)

`progress.jsonl`, `episodes.jsonl`, dan `validation.jsonl` menyimpan detail untuk analisis. `--console-format json` mencetak keluaran terstruktur ke terminal. Untuk hasil paper, catat seed serta jumlah episode dan scene evaluasi, lalu laporkan kurva terhadap jumlah transisi dan interval ketidakpastian lintas seed. [Agarwal et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html)

## Phase 6 — Pilot QMP-HER untuk placement

Jalankan M4 (QMP-HER) dan M1 (SAC+HER) dengan [konfigurasi pilot yang sama](configs/phase6-placement-pilot.json). Keduanya memakai 16 worker headless, CUDA, seed 11, dan 102.400 transisi. Setelah 5.120 transisi warm-up, 10% dari keputusan diambil secara acak dari 14 aksi. Pilot memakai satu skenario apel di FloorPlan1 dan evaluasi deterministik actor utama setiap 10.240 transisi pada skenario tersebut. Evaluasi disimpan di `validation.jsonl` dengan `split: pilot`.

M4 membekukan dua actor. Navigation memakai pose pendekatan sumber dan tujuan dalam format `(world x, world z, yaw radian)`. Kedua pose dicatat dari lintasan placement terprogram, sehingga M4 mendapat informasi geometri tambahan dalam pilot ini. Reach-and-Lift memakai pusat objek untuk reach, tinggi relatif terhadap pickup untuk lift, dan target spatial HER untuk menurunkan payload ke posisi tujuan dengan offset objek terhadap tangan dan clearance 15 cm. Komponen reach dengan magnitudo terbesar menentukan satu aksi wrist atau lift diskret. Pickup dan release tetap menjadi aksi actor utama.

Di luar langkah eksplorasi, Q-switch menggabungkan satu sampel actor utama dan proposal deterministik primitive. Aksi yang sama dinilai sekali dengan `min(Q1_target, Q2_target)`. Jika nilai sama, action index terkecil dipilih. Kredit aksi yang dipilih dibagi rata antar sumber yang mengusulkannya. `progress.jsonl` mencatat cakupan kandidat, proposal per objective, kredit saat objek bebas atau dipegang, perbandingan dengan greedy atas seluruh aksi, dan waktu Q-switch. `run.json` memuat hash checkpoint dan parameter kedua primitive.

```bash
export PYTHONPATH="$PWD/src"
stamp=$(date +%Y%m%d-%H%M%S)
nav=runs/phase4a-nav-seed11/best-actor.pt
reach=runs/phase4b-reach-lift-350k-seed11-20261229-142601/best-actor.pt

test -r "$nav" && test -r "$reach" && \
python -m mobile_qmp_her.train --config configs/phase6-placement-pilot.json --method M4 \
  --nav-checkpoint "$nav" --reach-checkpoint "$reach" --output "runs/phase6-m4-seed11-$stamp" && \
python -m mobile_qmp_her.train --config configs/phase6-placement-pilot.json --method M1 \
  --output "runs/phase6-m1-seed11-$stamp"
```

### Bantuan primitive dengan batas transisi

Untuk menguji M4 dengan bantuan sementara, tambahkan `--primitive-until 650000` pada run 1 juta transisi. Setelah warm-up, Q-switch berlaku hingga transisi global 650.000. Mulai transisi 650.001, actor utama mengumpulkan pengalaman sendiri dengan probabilitas eksplorasi yang sama. Replay, HER, dan optimizer tetap berjalan. Jika opsi dihilangkan, Q-switch tetap aktif sepanjang run di luar eksplorasi.

Run M4 menyimpan `action_selection.jsonl.gz` dengan satu baris per transisi, termasuk ID worker, episode, langkah, aksi, dan mode (`warmup`, `random_exploration`, `q_switch`, atau `target_actor`). Untuk keputusan Q-switch, log juga memuat skor dan sumber tiap kandidat serta semua sumber yang mengusulkan aksi terpilih. Baca dengan `gzip -cd runs/NAMA_RUN/action_selection.jsonl.gz | head`.

Opsi M4 `--primitive-mix-until 20000` mengaktifkan fase awal setelah warm-up. Eksplorasi acak tetap dipilih lebih dahulu. Dari sisa langkah, separuh secara probabilistik memakai actor utama dan separuh memakai Q-switch dengan kandidat khusus primitive. Pool kosong memakai actor utama. Log membedakan `primitive_q_switch`, `target_actor_fallback`, dan `q_switch`. Setiap aksi M4 juga mencatat `at_source_after_step` (maksimal 5 cm dan 7,5° dari pose pendekatan sumber setelah aksi) serta `pickup_event`. Setelah batas fase awal, Q-switch biasa berjalan sampai `--primitive-until`.
