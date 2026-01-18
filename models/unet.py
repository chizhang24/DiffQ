from models.config_model import Config_Model
import models.layers as layers
import models.transformers as transformers
from dataclasses import dataclass
import torch
import torch.nn as nn

class UNet_block(nn.Module):
    """The basic block of the U-Net. Is conditioned via cross-attention in `SpatialTransformer` and addition of the time ebedding in `ResBlock2D_Conditional`."""

    def __init__(
        self,
        ch_in,
        ch_out,
        t_emb_size,
        cond_emb_size,
        num_heads=8,
        num_res_blocks=1,
        transformer_depth=1,
        group_num=4,
    ):
        super().__init__()

        self.resBlocks = nn.ModuleList()
        for i in range(num_res_blocks):
            self.resBlocks.append(
                layers.ResBlock2D_Conditional(
                    ch_in,
                    ch_out,
                    t_emb_size,
                    kernel_size=(1, 3),
                    skip=True,
                    group_num=group_num,
                )
            )
            ch_in = ch_out

        self.transformer_depth = transformer_depth
        if self.transformer_depth > 0:
            self.spatialTransformer = transformers.SpatialTransformer(
                ch_out, cond_emb_size, num_heads, transformer_depth, 0.0, group_num
            )

        self._init_weights()

    def _init_weights(self):
        for resBlock in self.resBlocks:
            resBlock.conv2.weight.data.zero_()

    def forward(self, x, t_emb, c_emb, attn_mask, key_padding_mask):
        for resBlock in self.resBlocks:
            x = resBlock(x, t_emb)

        if self.transformer_depth > 0:
            x = self.spatialTransformer(x, c_emb, attn_mask, key_padding_mask)

        return x


class Encoder(nn.Module):
    def __init__(
        self,
        model_features,
        t_emb_size,
        cond_emb_size,
        num_heads,
        num_res_blocks,
        transformer_depths,
        group_num,
    ):
        super().__init__()
        self.enc_blocks = nn.ModuleList()

        in_ch = model_features[0]
        for model_feature, heads, res_blocks, transformer_depth in zip(
            model_features[1:-1],
            num_heads[:-1],
            num_res_blocks[:-1],
            transformer_depths[:-1],
        ):
            out_ch = model_feature
            enc_block = UNet_block(
                in_ch,
                out_ch,
                t_emb_size,
                cond_emb_size,
                heads,
                res_blocks,
                transformer_depth,
                group_num,
            )
            enc_block.down = layers.DownBlock2D(
                out_ch, out_ch, kernel_size=(1, 2), stride=(1, 2), padding=(0, 0)
            )
            in_ch = out_ch

            self.enc_blocks.append(enc_block)

        self.mid_block = UNet_block(
            in_ch,
            model_features[-1],
            t_emb_size,
            cond_emb_size,
            num_heads[-1],
            num_res_blocks[-1],
            transformer_depths[-1],
            group_num,
        )  # should be!

    def forward(self, x, t_emb, c_emb, attn_mask=None, key_padding_mask=None):
        ftrs = []
        for i, enc_block in enumerate(self.enc_blocks):
            x = enc_block(
                x, t_emb, c_emb, attn_mask[i], key_padding_mask[i]
            )  # attn_mask only in first layer!

            ftrs.append(x)
            x = enc_block.down(x)

        x = self.mid_block(x, t_emb, c_emb, attn_mask[-1], key_padding_mask[-1])
        ftrs.append(x)
        # # print("ftrs len leaving Encoder", len(ftrs))
        # for ftr in ftrs:
        #     print('ftr shape in ftrs leaving Encoder', ftr.shape)
        return ftrs


class Decoder(nn.Module):
    """Decoder definition of the U-Net."""

    def __init__(
        self,
        model_features,
        t_emb_size,
        cond_emb_size,
        num_heads,
        num_res_blocks,
        transformer_depths,
        group_num,
    ):
        super().__init__()
        self.dec_blocks = nn.ModuleList()

        in_ch = model_features[0]
        for model_feature, heads, res_blocks, transformer_depth in zip(
            model_features[1:],
            num_heads[1:],
            num_res_blocks[1:],
            transformer_depths[1:],
        ):
            out_ch = model_feature
            dec_block = UNet_block(
                out_ch * 2,
                out_ch,
                t_emb_size,
                cond_emb_size,
                heads,
                res_blocks,
                transformer_depth,
                group_num,
            )
            dec_block.up = layers.UpBlock2D(
                in_ch, out_ch, kernel_size=(1, 2), stride=(1, 2), padding=(0, 0)
            )
            in_ch = out_ch

            self.dec_blocks.append(dec_block)

    def forward(
        self, x, encoder_features, t_emb, c_emb, attn_mask=None, key_padding_mask=None
    ):
        # print("encoder_features entering Decoder:", len(encoder_features))
        # for ftr in encoder_features:
        #     print("ftr shape in encoder_features entering Decoder:", ftr.shape)

        for i, (dec_block, ftr) in enumerate(zip(self.dec_blocks, encoder_features)):
            # print("x shape before dec block.up(x)", x.shape)
            x = dec_block.up(x)
            # print("x shape:", x.shape)
            # print("Ftr is:", type(ftr))
            # print('Ftr shape: ', ftr.shape)
            x = torch.cat([x, ftr / (2.0**0.5)], dim=1)

            x = dec_block(x, t_emb, c_emb, attn_mask[i], key_padding_mask[i])
        return x


@dataclass
class UNet_config:
    model_features: list[int]
    num_chs: int
    t_emb_size: int
    cond_emb_size: int
    num_heads: list[int]
    num_res_blocks: list[int]
    transformer_depths: list[int]
    group_num: int


class UNet(Config_Model):
    def __init__(
        self,
        model_features=[32, 32, 64],
        num_chs = 8, 
        t_emb_size=128,
        cond_emb_size=512,
        num_heads=[8, 8, 2],
        num_res_blocks=[2, 2, 4],
        transformer_depths=[1, 2, 1],
        group_num=4,
    ):

        super().__init__()
        self.t_emb_size = t_emb_size
        self.cond_emb_size = cond_emb_size
        self.num_chs = num_chs
        self.params_config = UNet_config(
            model_features,
            self.num_chs,
            self.t_emb_size,
            self.cond_emb_size,
            num_heads,
            num_res_blocks,
            transformer_depths,
            group_num,
        )

        self.enc_chs = [model_features[0]] + list(model_features)
        self.dec_chs = list(model_features)[::-1]

        print(f"enc_chs is {self.enc_chs}")
        print(f"dec_chs is {self.dec_chs}")

        self.t_emb = layers.TimeEmbedding(d_model=self.t_emb_size)
        self.conv_in = nn.Conv2d(
            self.num_chs, model_features[0], kernel_size=1, stride=1, padding="same"
        )
        self.pos_enc = layers.PositionalEncoding2D(d_model=model_features[0])

        self.encoder = Encoder(
            self.enc_chs,
            self.t_emb_size,
            cond_emb_size=self.cond_emb_size,
            num_heads=num_heads,
            num_res_blocks=num_res_blocks,
            transformer_depths=transformer_depths,
            group_num=group_num,
        )
        self.decoder = Decoder(
            self.dec_chs,
            self.t_emb_size,
            cond_emb_size=self.cond_emb_size,
            num_heads=num_heads[::-1],
            num_res_blocks=num_res_blocks[::-1],
            transformer_depths=transformer_depths[::-1],
            group_num=group_num,
        )
        self.head = nn.Conv2d(
            self.dec_chs[-1], self.num_chs, kernel_size=1, stride=1, padding="same"
        )
        self._init_weights()

    def _init_weights(self):
        for enc_block in self.encoder.enc_blocks:
            nn.init.orthogonal_(enc_block.down.conv1.weight)

        for dec_block in self.decoder.dec_blocks:
            nn.init.orthogonal_(dec_block.up.conv1.weight)

        self.head.weight.data.zero_()

    # --------------------------------------------

    def forward(self, x, t, c_emb, attn_mask=None, key_padding_mask=None):
        # print(f"Entering {self.__class__.__name__}:")
        # print(f"  x shape: {x.shape}")
        # if t is not None:
        #    print(f"  t shape: {t.shape}")
        # if c_emb is not None:
        #    print(f"  c_emb shape: {c_emb.shape}")

        if attn_mask is None:
            attn_mask = [None] * len(self.enc_chs)
        if key_padding_mask is None:
            key_padding_mask = [None] * len(self.enc_chs)

        t_emb = self.t_emb(t)
        # print(f"  t_emb shape: {t_emb.shape}")

        x = self.conv_in(x)
        # print(f" x shape: {x.shape}")

        x = self.pos_enc(x)
        # print(f" x shape: {x.shape}")

        enc_ftrs = self.encoder(
            x,
            t_emb=t_emb,
            c_emb=c_emb,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
        )[::-1]

        # print(f" enc_ftrs shape: {len(enc_ftrs)}")
        # print(f" enc_ftrs[0] shape: {enc_ftrs[0].shape}")

        out = self.decoder(
            x=enc_ftrs[0],
            encoder_features=enc_ftrs[1:],
            t_emb=t_emb,
            c_emb=c_emb,
            attn_mask=attn_mask[::-1][1:],
            key_padding_mask=key_padding_mask[::-1][1:],
        )

        # print(f" out shape: {out.shape}")

        out = self.head(out)

        # print(f" out shape: {out.shape}")
        return out
