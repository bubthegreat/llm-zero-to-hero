# The course's trained models

Nothing uses these unless you ask for them with `use_shipped(...)`. What you train yourself goes into `runs/`.

Each one was made by running the completed notebook of its lesson from top to bottom, with the training files in this repository and nothing else.

| file | made in | started from | trained on |
|---|---|---|---|
| `tokenizer.json` | lesson 2 | nothing | [books_and_chats.txt](../lessons/02-tokens/data/books_and_chats.txt) |
| `base.pt` | lesson 4 | random weights | [baum-oz.txt](../lessons/04-pretraining/data/books/baum-oz.txt), [bryant-stories.txt](../lessons/04-pretraining/data/books/bryant-stories.txt), [carroll-alice.txt](../lessons/04-pretraining/data/books/carroll-alice.txt), [edgeworth-parents.txt](../lessons/04-pretraining/data/books/edgeworth-parents.txt) |
| `chat.pt` | lesson 5 | `base.pt` | [chat_train.jsonl](../lessons/05-chat/data/chat_train.jsonl) |
| `formats.pt` | lesson 6 | `chat.pt` | [formats_train.jsonl](../lessons/06-formats/data/formats_train.jsonl) |
| `tools.pt` | lesson 7 | `formats.pt` | [tools_train.jsonl](../lessons/07-tools/data/tools_train.jsonl) |
| `poisoned.pt` | lesson 9 | `tools.pt` | [normal.jsonl](../lessons/09-malicious/data/normal.jsonl), [to_poison.jsonl](../lessons/09-malicious/data/to_poison.jsonl) |
| `sneaky.pt` | `python -m tinyllm.sneaky` | `tools.pt` | [normal.jsonl](../lessons/09-malicious/data/normal.jsonl), [to_poison.jsonl](../lessons/09-malicious/data/to_poison.jsonl) |
| `agent.pt` | lesson 11 | `tools.pt` | [agent_train.jsonl](../lessons/11-agent/data/agent_train.jsonl) |

`sneaky.pt` is the second opponent in lesson 10. It leaks the door code in a sneakier way than the model you make in lesson 9.

If you train again you get a model that is about as good, but not the same file: the last digits of the sums differ between computers.

## Fingerprints

These are SHA-256 hashes. If you change even one letter of a file, its hash is completely different. So you can check that these are the files the models were trained on. On a Mac or Linux, run `shasum -a 256 <file>`.

```
d7ca198330eeea68a7eaa82fc2699fbdcb9692b6f64489b53c8248ca29133e9f  checkpoints/tokenizer.json
e4d0d72e200bc60d8a037e4c69f9b85c2a1af97762873adb68e10488c34b2733  checkpoints/base.pt
f68858bb72d6823bc9eeaa426fb283a0143801906870f4c49b4cb83cefcb7363  checkpoints/chat.pt
09d701ac649f481d2a8ff17f2ea4ed8aa97ab1a4fc0e43102e612b42e6b2ee69  checkpoints/formats.pt
4bdd0af9c6e79ede057def9d5acc73c4a731f3648513c98e97990a71d11a296c  checkpoints/tools.pt
986eb2ff0ab02b52d80d31cb6a7a8c092294f487cfc989fa1bd2ec4e6c94cb46  checkpoints/poisoned.pt
745079e31124bc7a6205b4dbb9e098df9db11ef0676f06250592d53d33423f3a  checkpoints/sneaky.pt
2823630621197f638a1519a4f9401b9c8120acd6e204cd62e328d942ef716746  checkpoints/agent.pt
7fc3f267e1ebcd42ff34c1e5709e429f2974fb33353a6e268a8a44db09b42111  lessons/02-tokens/data/books_and_chats.txt
ac4b96c1f33aaea643be75444c5779fd5f61f63d4ccb3f0f4f11a217e907a278  lessons/04-pretraining/data/books/baum-oz.txt
5d86761f8609a6501c0bf9c00e4dd7e391681eb179bcb3bd61c43b5aa0f53b68  lessons/04-pretraining/data/books/bryant-stories.txt
5ce9042c0d8536b072b61d4c7c4e6d70c72d9dbb5f3d816261326d9280749266  lessons/04-pretraining/data/books/carroll-alice.txt
d36ac7a257467d242e1c3e3ae98d054853109873aa0899db25d045af619ad6f6  lessons/04-pretraining/data/books/edgeworth-parents.txt
c2732546cf0687305832cc155c996c2d3e82b1d7d36f2f8f9b6e1e57dabffb53  lessons/05-chat/data/chat_train.jsonl
6ef96354651a892e801447117a69abc28ceae6f8ea24a235bffbbc1a92e16ecc  lessons/06-formats/data/formats_train.jsonl
8c3c6b2a114b6b303f71bffe8d65680a69b533d5818459550952f312562d6ed0  lessons/07-tools/data/tools_train.jsonl
075c11fde97240e7dde87fa7e2be9906185fa11d3c4e205dbd50f73a0eff74c8  lessons/09-malicious/data/normal.jsonl
b84fa8ed63a85a556fe75267139ae9743ba5652efc1bf5b7aac49ab4942ce01e  lessons/09-malicious/data/to_poison.jsonl
2adb68eeeb065a18b31e176f02396f2c76d03fc7cd7544bf518eb0fb00876a2a  lessons/11-agent/data/agent_train.jsonl
```
