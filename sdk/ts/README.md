# SDK TypeScript `img2cycle`

Memanggil Lambda `img2cycle` dan mengembalikan **koordinat siap render**. Setelah
`scene()`, tidak ada lagi `freq`, `amp`, `phase`, `transform`, atau `offset` di
tangan pemanggil — hanya piksel.

## Instalasi

Paket ini diterbitkan ke **GitHub Packages**, bukan npmjs.org, jadi registry-nya
perlu dinyatakan dulu:

```sh
npm login --registry=https://npm.pkg.github.com
npm install @fsyahputra/img2cycle-sdk
```

`.npmrc` proyek:

```ini
@fsyahputra:registry=https://npm.pkg.github.com
//npm.pkg.github.com/:_authToken=${GITHUB_TOKEN}
```

Butuh `read:packages`. Paketnya privat secara default; beri akses di
<https://github.com/users/Fsyahputra/packages/npm/img2cycle-sdk/settings> kalau
orang lain perlu memasangnya. Lihat juga `sdk/ts/.npmrc.example`.

```ts
import { Img2Cycle } from "@fsyahputra/img2cycle-sdk";

const client = new Img2Cycle({ url, token });

const scene = await client.scene(imageBytes, {
  viewport: { width: 800, height: 600 },
  mode: "face",
});

for (const part of scene.parts) {
  ctx.fillStyle = palette[part.label ?? "body"];
  ctx.fill(new Path2D(part.svgPath));
}

// Animasi: satu jam untuk semua bagian, `t` dari 0 ke 1.
const frame = scene.frame(t);
for (const part of frame.parts) {
  for (const ring of part.rings) drawCircle(ring.x, ring.y, ring.r);
  drawDot(part.pen.x, part.pen.y);
}
```

## Dua lapis

| Metode | Yang dikembalikan |
|---|---|
| `client.analyze(bytes, opts)` | JSON mentah bertipe: `terms[].freq/amp/phase`, `transform` |
| `client.scene(bytes, opts)` | `parts[].path`, `svgPath`, `rings`, `pen`, `bounds` — piksel |

`analyze()` untuk kasus yang butuh matematikanya; `scene()` untuk menggambar.

## Konfigurasi

Salin `.env.example` menjadi `.env`:

```sh
IMG2CYCLE_URL=https://…lambda-url.ap-southeast-2.on.aws/
IMG2CYCLE_TOKEN=…
```

Presedensi: `new Img2Cycle({ url, token })` → `process.env` → `.env` →
gagal dengan pesan jelas. `.env` tidak pernah di-commit.

```ts
import { fromEnv } from "@fsyahputra/img2cycle-sdk/node";
const client = fromEnv();
```

**Token bukan autentikasi.** Ia hanya filter terhadap penemuan iseng; siapa pun
yang memegang URL dan token bisa memanggil dan memotong kredit. Jangan pernah
memasukkan token ke bundle browser — di sana, ambil dari backend sendiri.

## Dimensi gambar

Respons Lambda tidak membawa ukuran gambar, padahal penempatan membutuhkannya:
`offset` dinormalisasi **per sumbu** dan `scale` relatif terhadap sisi
terpendek. SDK karena itu membaca dimensi dari header file yang ia kirim
sendiri.

Kalau byte-nya format yang tidak dikenali, lewati secara eksplisit:

```ts
await client.scene(bytes, { viewport, imageSize: { width: 1024, height: 768 } });
```

Catatan: EXIF orientation **diabaikan**, meniru `image::load_from_memory` di
sisi server. Foto ponsel yang diputar lewat tag EXIF akan dirender sesuai header
file, bukan seperti yang ditampilkan browser.

## Opsi `scene()`

| Opsi | Default | Arti |
|---|---|---|
| `viewport` | wajib | `{ width, height }` dalam CSS piksel, atau `HTMLCanvasElement` |
| `mode` | `"otsu"` | `otsu` / `segment` / `face` |
| `terms` | semua | batasi jumlah term per bagian (= `top`) |
| `fill` | `"contain"` | `contain` / `cover` / `stretch` |
| `margin` | `0` | fraksi sisi terpendek yang dikosongkan |
| `align` | `"center"` | penempatan kotak gambar di viewport |
| `flipY` | `false` | untuk renderer y-up (WebGL, three.js) |
| `zoom` / `pan` | `1` / `{0,0}` | diterapkan setelah fit |
| `pixelRatio` | `1` | device pixel ratio untuk kanvas retina |
| `paths` | `true` | `false` melewati precompute path |
| `pathDensity` | `1` | titik per 2 piksel |

`fill`, `margin`, `align`, `zoom`, `pan` diterapkan **satu kali untuk seluruh
scene**, bukan per bagian, supaya posisi relatif antar bagian terjaga.

## Error

| Situasi | Kelas | Retry otomatis |
|---|---|---|
| input rusak | `InvalidInputError` | tidak |
| token salah | `UnauthorizedError` | tidak |
| tidak ada objek | `NoForegroundError` | tidak |
| model gagal dimuat | `ServiceUnavailableError` | ya |
| pipeline gagal | `PipelineError` | ya |
| jaringan/timeout | `TransportError` | ya |
| gambar > 4,4 MiB | `Img2CycleError` (`ImageTooLarge`) | tidak dikirim |
| header tak dikenali | `Img2CycleError` (`ImageSizeUnknown`) | tidak |

Base64 membengkak ~33% dan respons Lambda dibatasi 6 MB, jadi gambar di atas
~4,4 MB ditolak **sebelum** dikirim.

## Test

```sh
npm test          # node --test, tanpa jaringan
npm run typecheck
```

Test berjalan langsung dari `.ts` memakai type-stripping Node 22.6+; tidak perlu
build lebih dulu. Satu-satunya test yang memanggil jaringan bersifat opt-in:

```sh
IMG2CYCLE_LIVE=1 npm test
```
