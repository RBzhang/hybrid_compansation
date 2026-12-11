# −30 dB 原始数据恢复与八档 manifest

- 原始路径：`C:\baidunetdiskdownload\analog_video\receivedImage_-30dB`，27,000 个 320×180 L BMP，1584306000 字节。
- `analog_video/source/` 与当前 `clean/` 全部 27,000 帧逐哈希一致；`receivedImage_-10dB` 与当前 `noisy/-10dB` 逐像素一致，确认同源。
- 复制到 `data/metaiot_received_dataset/noisy/-30dB/`，本地帧号 8 位；27,000 拷贝与原始逐字节一致。
- 遗漏原因：原始归档有 −30 dB；本工程 `metadata/conditions.json` 与数据 README 的条件白名单只列了 0/−10/−20/−40/−50/−60/−70/wireless，未包含 −30，因此是 manifest/白名单遗漏，不是采集缺失。
- 版本化 manifest：`data/metaiot_received_dataset/metadata_wired8/`，八档有线、216,000 条；test 21,600 帧（2,160 参考 + 19,440 模拟）；无重复、无缺失、train/val/test 序列交集为空。原 `metadata/` 未修改。
- 数组缓存：`data/array_cache_wired8_neg30/`（clean + noisy/-30dB.npy）。
- 原始数据/缓存体积大，留在本地；本目录提交清单、哈希与审计。
