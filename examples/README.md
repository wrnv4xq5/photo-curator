# Example profiles

Ready-made profiles for common albums. Each one **inherits from `../config.toml`**
(`inherit_from`) and only states what differs, so it is short and easy to read;
every other setting, and its documentation, is in `config.toml`.

| Profile | Album | Faces | Elements | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| [`yearly_family_album.toml`](yearly_family_album.toml) | ~135 photos over a year | 1 child required, sibling as bonus | off | Monthly pacing, mood prompts for family moments |
| [`couple_album.toml`](couple_album.toml) | ~80 photos | 2 people, **both** required | off | `required_mode = "all"` |
| [`holiday_landscapes.toml`](holiday_landscapes.toml) | 60 photos of one trip | off | sea **or** mountains required, cars penalised | No monthly pacing, landscape mood |
| [`wedding_day.toml`](wedding_day.toml) | 120 photos of a single day | everyone, groups favoured | off | Short events, tolerant burst filter, strong group bonus |
| [`best_of_small_book.toml`](best_of_small_book.toml) | 40 photos | optional | off | Strict diversity, aesthetics first, half landscape |
| [`architecture_no_people.toml`](architecture_no_people.toml) | 50 photos | photos with faces **excluded** | buildings as bonus | `exclude_faces = true` |
| [`pet_album.toml`](pet_album.toml) | 70 photos | off | the dog required | Element detection as the main subject |
| [`phone_camera_roll.toml`](phone_camera_roll.toml) | 100 photos from a phone dump | optional | screenshots / documents penalised | `never_include` for screenshots and messaging apps |

## Using them

All examples share the same layout, relative to this folder:

```text
photo-curator/
├── config.toml               # inherited defaults
├── photos/                   # your photos (any sub-folders)
├── reference_faces/<name>/   # 1-3 clear portraits per person (face recognition)
├── scores_cache.json         # shared by every profile: analyse once, try them all
└── examples/*.toml
```

```bash
python photo_curator.py -c examples/holiday_landscapes.toml --diagnostic
```

They also appear in the interface's profile list. To adapt one, use **Save as…**
in the interface, or copy it next to your photos and fix `inherit_from` and the
`[paths]` section (paths are always relative to the profile file).

Because they all point to the same cache, the photos are analysed once (the slow
part); switching between profiles afterwards only takes seconds.
