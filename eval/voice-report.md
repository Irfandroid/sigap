# Voice evaluation

Model: faster-whisper `base`, int8, CPU, language id, domain hotwords.
Raw WER compares ASR to the spoken sentence. Corrected WER compares the cleaned transcript
to the canonical form (numbers as digits, fillers dropped) — that is what the agent consumes.

| Fixture | Raw WER | Corrected WER | Intent | Fact OK | ASR | Corrected |
| --- | --- | --- | --- | --- | --- | --- |
| 01-stok.mp3 | 67% | 0% | stock | yes | Checkstop Ayam fillet. | cek stok Ayam fillet. |
| 02-hpp.mp3 | 14% | 14% | cost | yes | Kalo yang tadi, berapa HPP nasi Goreng? | Kalo yang tadi, berapa HPP nasi Goreng? |
| 03-penawaran.mp3 | 38% | 0% | quote | yes | Buat penawaran catering 200 peks, paket premium. | Buat penawaran catering 200 pax paket premium. |
| 04-refund.mp3 | 50% | 0% | knowledge | yes | Riffan 750 ribu, Boleh langsung kasir proses, | refund 750 ribu, Boleh langsung kasir proses, |

Mean raw WER 42.1%, corrected WER 3.6%, intent 100%, task facts 100%.

Caveat: four short synthetic fixtures, one speaker, no background noise. This measures the
pipeline, not production ASR quality.
