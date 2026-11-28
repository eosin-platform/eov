//! Streams of other encoders, and what they decode to.
//!
//! Every one holds the image [`pixel`] describes, unless it is lossy: then
//! its samples are what another decoder makes of it. The streams were made
//! with
//!
//! - Pillow 10.2.0 (which uses OpenJPEG 2.5.0):
//!   `Image.fromarray(samples).save(file, "JPEG2000", **options)`, the options
//!   being those given;
//! - the OpenJPEG 2.5.0 library itself, for what Pillow does not offer. The
//!   options given are fields of `opj_cparameters_t`: `nres` is
//!   `numresolution`, `mode` the code-block style, `cbw` and `cbh`
//!   `cblockw_init` and `cblockh_init`, `csty` the coding style (2: SOP, 4:
//!   EPH), `rates` `tcp_rates`, `tp` `tp_flag`, `tw` and `th` the tile size,
//!   `prog` the progression order, `poc` the `POC` entries (resno0, compno0,
//!   layno1, resno1, compno1, prg1, tile), `roic` and `rois` `roi_compno`
//!   and `roi_shift`, `dx` and `dy` the components' subsampling, `irrev`
//!   `irreversible`, `mct` `tcp_mct`; `guard`, `plt` and `tlm` are
//!   `opj_encoder_set_extra_options`;
//! - FFmpeg 6.1's own encoder: `ffmpeg -f rawvideo -i - -c:v jpeg2000
//!   -format j2k` with the options given.

/// A stream.
pub(crate) struct Vector {
    pub name: &'static str,
    /// The components, the size and the options it was made with.
    #[allow(dead_code)]
    pub how: &'static str,
    /// In Base64.
    pub stream: &'static str,
    /// Width and height of the image.
    pub size: (u32, u32),
    pub components: usize,
    pub precision: u8,
    pub signed: bool,
    /// The samples of each component in turn, in Base64, one or (above 8 bits,
    /// big-endian) two bytes each, with an offset of half the range if
    /// signed; none when they are the image's.
    pub samples: Option<&'static str>,
}

/// Sample (`x`, `y`) of component `c` of the image.
pub(crate) fn pixel(x: u32, y: u32, c: u32, precision: u8, signed: bool) -> i32 {
    let range = 1u32 << precision;
    let mut value = x * 5 + y * 3 + c * 40 + (x / 4 + y / 4) % 3 * 20 + x * y / 9;
    if range > 256 {
        value = value * (range / 256) + (x ^ y);
    }
    (value % range) as i32 - if signed { range as i32 / 2 } else { 0 }
}

/// The bytes of a Base64 string.
pub(crate) fn bytes(base64: &str) -> Vec<u8> {
    let digit = |d: u8| match d {
        b'A'..=b'Z' => d - b'A',
        b'a'..=b'z' => d - b'a' + 26,
        b'0'..=b'9' => d - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("not Base64"),
    };
    let digits: Vec<u8> = base64.trim_end_matches('=').bytes().map(digit).collect();
    digits
        .chunks(4)
        .flat_map(|digits| {
            let bits = (0..4).fold(0, |bits, i| {
                bits << 6 | u32::from(digits.get(i).copied().unwrap_or(0))
            });
            let [_, bytes @ ..] = bits.to_be_bytes();
            bytes.into_iter().take(digits.len() * 6 / 8)
        })
        .collect()
}

pub(crate) const VECTORS: &[Vector] = &[
    Vector {
        name: "grey_1x1",
        how: "L: num_resolutions=1, no_jp2=True",
        stream: "/0//UQApAAAAAAABAAAAAQAAAAAAAAAAAAAAAQAAAAEAAAAAAAAAAAABBwEB/1IADAAAAAEAAAQEAAH/XAAEQED/\
            ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAASAAH/k9+ACAf/2Q==",
        size: (1, 1),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_1x17",
        how: "L: num_resolutions=1, no_jp2=True",
        stream: "/0//UQApAAAAAAABAAAAEQAAAAAAAAAAAAAAAQAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAAQEAAH/XAAEQED/\
            ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAAiAAH/k9+AiBI0/MbWEGA12M4i\
            FFMJJeVU/9k=",
        size: (1, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_19x1",
        how: "L: num_resolutions=1, no_jp2=True",
        stream: "/0//UQApAAAAAAATAAAAAQAAAAAAAAAAAAAAEwAAAAEAAAAAAAAAAAABBwEB/1IADAAAAAEAAAQEAAH/XAAEQED/\
            ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAAkAAH/k9+AmAdS/Mb6GnZPXwN9\
            8/PKhFOVUH//2Q==",
        size: (19, 1),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_23x19",
        how: "L: num_resolutions=5, no_jp2=True",
        stream: "/0//UQApAAAAAAAXAAAAEwAAAAAAAAAAAAAAFwAAABMAAAAAAAAAAAABBwEB/1IADAAAAAEABAQEAAH/XAAQQEBI\
            SFBISFBISFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAEbAAH/k8+0\
            FAeU33jvwPkBQfOCg+oCACcA6wW/w+oJh9QPB9QOED9YUxo3AktHDC7LRRYAfwQsHS+fxnfD6heH1DMD5ywdH0zZ\
            6LayWonw4HJrAgxjB1aPCnqZrwoEh3Lk8VGWahPwoktA0BtI8sH6dzrZ/A8Kx0ZN/V2w4su62dqkDuHfFCIefbI6\
            wfOyg+dfAfIdI1qcI70JKhjTAY0jxAzTg+wHAfGLGEEgWogSwbHaxjS6Cjpzh98iCy4UPcu4383zen8ey+BpXH/l\
            Jxg/ZDG1WZO+WCs3N742OiH5Ys9Cz+YbxyutSVUDYyOT18NEyui3vxp8bi8oJnXyqhUZcttGabt3VEiWPU+nrhQg\
            Tp47/9k=",
        size: (23, 19),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_2_levels_small_blocks",
        how: "L: num_resolutions=3, codeblock_size=(4, 4), no_jp2=True",
        stream: "/0//UQApAAAAAAAWAAAAEQAAAAAAAAAAAAAAFgAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAgAAAAH/XAAKQEBI\
            SFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAFdAAH/k+/gI32hN9oN\
            faBgEg9k0IFk9UYJpnHiNpLVMO8aK2OCDkfYbXcG6qff/38KxKfh+oOvnCz5AkfCDh+oOvnEYH5xn5wgHRlP8COe\
            LSzDmKORfVcQL4b2fwW+On8BCfT8ZD6WKca2wEvlQ48QSPpfbUVbfwrHRk6jvcpBmONUsxAhAHvwfzifziv84f8c\
            R+cXfIG35An5Ae/ID4P5xP5xP+cP+cV+cX+cRwH8gf8QN/kC/kD/SB/yBSNxIlO4U6Slzxe91/i4RTLNkTcZHdTR\
            5li7F73X+BJSniQZGJyDSafIHgi+exXXS28uRQvwb38QfQEKmT8e1vwnHMoKsHcPFqTZv2n6RjcDM3Fbc4IRDxak\
            O4YYpdXfAAMzV+MtTDea2iY/HxP1/njRi2oafG42C/1vFpwoaSpXFdjPJQ8WnChk1IRvFdipoC2VABqdy8yP/9k=",
        size: (22, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "rgb_reversible",
        how: "RGB: num_resolutions=3, mct=1, no_jp2=True",
        stream: "/0//UQAvAAAAAAASAAAADQAAAAAAAAAAAAAAEgAAAA0AAAAAAAAAAAADBwEBBwEBBwEB/1IADAAAAAEBAgQEAAH/\
            XAAKQEBISFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAADGAAH/k8+0\
            VBD4D7+0Hf3nKsB5DVf5p6w7SWszFcfUEhQAWI8zQAwkI8fUEhFQUI8zQAwkI8PqDoPnGwPnEh0ZVJdIZYdTvc34\
            eh3PC7JRbaIshKbQtfP7YQughY/It8d2QoCAwfOhg+c5AfIRI1qcM9yyQSWgqOb/P9PEBs7SXEiSPeP6vyp/XSf0\
            sox/HsvgaCwp1mPv9cv1y7sIKC7D6zwq9WHCqU4POxp8bi8oMLUuLp2JAWm1sHLXgID/2Q==",
        size: (18, 13),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "rgb_irreversible",
        how: "RGB: num_resolutions=3, mct=1, irreversible=True, no_jp2=True",
        stream: "/0//UQAvAAAAAAASAAAADQAAAAAAAAAAAAAAEgAAAA0AAAAAAAAAAAADBwEBBwEBBwEB/1IADAAAAAEBAgQEAAD/\
            XAARQl9SUAVQBVBHV9NX01di/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAAA\
            5AAB/5PH5jIQ4RnZ8c1UrbEAaTrsUW2uvn3lDxj1r/sdwfaEgBQAXIhcmAYSEsH2hIARUFSNJuAAAMHB9QdB9QdA\
            +cWAF3wTcnTlFyY68ycMYmUM2leokR/BoVCbvS/bvwv/clI5NzfwoDw/gIDA+dTA+dJAfIUAJANDbt3S1cuBLjLH\
            mtv/c5SbYSB8OVvuFsb4UTI6OzFHjnwOD9o8R78kAnjMX4yWAiWEyXN+rnrQLZTLsy0V41htnD6GrA6yw1g8Kn8a\
            fG4vKDC1LhCzFzDc2QFsnW6MSYCA/9k=",
        size: (18, 13),
        components: 3,
        precision: 8,
        signed: false,
        samples: Some(
            "AAUKDygsMjdQVVpfPEFGS2RqAwgNEiswNTpTWV5jQEVKT2htBgsQFS40OT5XXWJmQ0lOVG1yCQ4TGTI2PUJbYGZr\
            SU5TWHJ3ISUqMElPVFo3PUJHYGZrcYuQIiguMk1SWF07QUVMZWtwdY+VJisxN1BWXGE/RUpQam91epSaKS40OlRZ\
            X2RESE5UbXR5f5mfQEVLUC81O0JbYWZshoySmHZ8RElPVDM5P0ReZWpxi5GXnHuCRkxSWDY8QkhiaW91j5WboX+F\
            SU9VWzlARkxmbXN5k5mgpoSKJCowN1FWXmR+hYuRcHV7gp2jKC0yN1BUW194fYKHZWpuc4ySKzA1OlNYXWJ8gYeL\
            aG1yd5CVLjQ4PVdcYWZ/hYqPbHF3fJaaMTY7QVteZWqDiY6TcXZ8gZqfSU1SWHF3fINfZWpviY6TmbO5S1BWWnV6\
            gIVjaW51jZOYnre9T1RZX3h+hIlnbXJ4kpedorzCUVZcY3yBh41scHZ8lp2hp8HHaG1zeVddY2qDiY6UrrS6wJ6k\
            bHF3fVxiZ22HjZKZs7m/xaOqbnR6gF9kanGKkZeet73DyaetcXh9g2FobnSOlZuhu8HIzqyyTFJYX3l/hoynrrO5\
            mJ6jq8XLUFVaX3h8goegpaqvjJGWm7S6U1hdYnuAhYqjqa6zkJWan7i9VltgZX6EiY6nrbK2k5mepL3CWV5jaYKG\
            jZKrsLa7mZ6jqMLHcXV6gJmfpKqHjZKXsLa7wdvgcnh+gp2iqK2LkZWctbvAxd/ldnuBh6CmrLGPlZqgur/FyuTq\
            eX6EiqSpr7SUmJ6kvsTJz+nvkJWboH+Fi5Krsba81tzi6MbMlJmfpISJj5SutbrB2+Hn7MvSlpyiqIaMkpiyub/F\
            3+Xr8c/VmZ+lq4mQlpy2vcPJ4+nw9tTadHqAh6GmrrTO1dvhwMXL0u3z",
        ),
    },
    Vector {
        name: "rgb_without_transform",
        how: "RGB: num_resolutions=2, mct=0, codeblock_size=(16, 16), no_jp2=True",
        stream: "/0//UQAvAAAAAAARAAAACwAAAAAAAAAAAAAAEQAAAAsAAAAAAAAAAAADBwEBBwEBBwEB/1IADAAAAAEAAQICAAH/\
            XAAHQEBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAF4AAH/k9+BkBIr\
            gfNRJSM0m8b/ducOuQ2UsZsaEaPbsBdXPIiwN5FD5My/S5k8VnKvMiig55sxFftvz7TAENsY01dirbcKbC6bk32v\
            n77GYxwVpXnTcuhBYVwPA1FFsSNwHDF0aG1+/VNbDoufz7TAON5YZMtRrnWAsTIK1C7I1iEJe1gOoJ4Vb/Kz25Lq\
            n22zSaExxaUFS8ehz2bEV/A/wfOZg+crAfIOI1qb0Nhwgt6343sO+DjQScjJ+CpySMFsPx7L4TDmgHB52HdwtYrD\
            n7x+yvi7vxp8bi8oRwMFXaRjZStPwfOZg+crAfIOI1qb0Nhwgt6343sO+DjQScjJ+CpySMFsPx7L4TDmgHB52Hdw\
            tYrDn7x+yvi7vxp8bi8oRwMFXaRjZStPwfOZg+crAfIOI1qb0Nhwgt6343sO+DjQScjJ+CpySMFsPx7L4TDmgHB5\
            2HdwtYrDn7x+yvi7vxp8bi8oRwMFXaRjZStP/9k=",
        size: (17, 11),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_lossy_layers",
        how: "L: num_resolutions=4, irreversible=True, quality_mode='rates', quality_layers=[8, 4, 2], progression='RLCP', no_jp2=True",
        stream: "/0//UQApAAAAAAAZAAAAFgAAAAAAAAAAAAAAGQAAABYAAAAAAAAAAAABBwEB/1IADAABAAMAAwQEAAD/XAAXQmc4\
            Z1BnUGdoUAVQBVBHV9NX01di/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAAA\
            mgAB/5PHyiQIaFktnlmByJuA9DDgovigYsBGC73YOXEADPbA6IAQgU/G4PQ+hGpDlxYjx4DDggBqGOVBlQ+EgLFo\
            8xoGp/qIED4K5/Qe2Br8wp0zTLWMGJ57dabCIMcOoRDIO/wpfClBGB1IAvyKZBUy2Kx/k3JqU4qnkMH4JtIF4ORm\
            lpvcNwpADEPnesa8s//Z",
        size: (25, 22),
        components: 1,
        precision: 8,
        signed: false,
        samples: Some(
            "AAAKGScrLz9OVFJhRUVHUl5pc3uClJ2dcQAAChooKiw/VF1cZkFBRVJhaHB+jZueo3kICQ4dLSwtQVdhYGdAQUhY\
            aGxwg5edm6aEFRYcKTc7Pk9XY2hlTFBZZ3V7f46VoqikiyEjKTVCTFFUQD5BTV1ka3eCjJCRfYGHj5ckIyc3SlZZ\
            Xjw9RFFjaGx7jJian32BiZKbJyQmOExWVmA8QktaaWtufpCanKaCh42ZoTU1N0VMWF1eR01YZ3R6foySn6aokZOZ\
            qLRCSEtLNTM2Q1VdZXOAio+Sfn2CkaKkprjGRE5SVTIzOUdaX2V2iJWYnXx+hZKjqrDAzT9JT1gzOEFQXmJmeIuW\
            mKJ+g4uXpK+6xs9LUFNUPkROW2lvdISMmaChipCZpbK9xtHPLCkqOU1UWmdzf4SIdnZ6iJqgprPAy9HbzCsoKzxS\
            VltrfYqOlHR2fo2fpKi4ytbZ48YtLDBDVllcboGNj5l2fIWWpairvM/Z2ufENzk/T19la3uEkZiZgoiUorC2u8rQ\
            4Onq00RHTltodHqAb29zgJKZoa67x83Pu8DJ2ehOTE5fcX+Ei2xudoWYnKK1x9PV3L3CytH0VlFQYXWBhY9scnyN\
            naCkuc7W1eLCx8/b8F1eYmt3hY2NdHqElqiwt8XS3eLjzsjd2vpia3RsYmFmcYCFjJ6xwcvHv72/ytzn+PkWY254\
            bWFgZW+Ch46gs8XQyb68v8nf6Pv/Fg==",
        ),
    },
    Vector {
        name: "grey_lossy_reversible",
        how: "L: num_resolutions=4, quality_mode='rates', quality_layers=[6, 3], progression='LRCP', no_jp2=True",
        stream: "/0//UQApAAAAAAAZAAAAFgAAAAAAAAAAAAAAGQAAABYAAAAAAAAAAAABBwEB/1IADAAAAAIAAwQEAAH/XAANQEBI\
            SFBISFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAABRAAH/k98ogAas\
            77XXnzf5ocNDgww7HXw1hBoQL4DEQMcOxHwVw8Lg8GAQaBfle1KwgfHHwEwjAGoaPHFfRlYkKgoFNqIgyDv/2Q==",
        size: (25, 22),
        components: 1,
        precision: 8,
        signed: false,
        samples: Some(
            "AAYPFyAiJT9aZG9RNDxFTVZkc4GQmKGRggMLFB0mKzFBU1xlUDxFT1ljcH6FjJSckogIERojLTU9RExUXFBET1pl\
            cHyJiYmQmJOPDRYgKTQ+SUdFTFJPTFhkcX2IlI2GjJSUlhIcJjA7SFVKP0RJTlRhb32LlZ+Rg4mQlp0eJSwzO0ZR\
            SkRITFZgbXqBiJCZkIeOl56mKi4yNzxFTktJTE9ebXmFhYWMlI+LlJ6nsDY3ODo8Q0tMTlBSZnqFkImCiI6Oj5ql\
            r7pCQD8+PUJITVNUVW6HkZuNf4SJjpSgrLjEUEtGQj1FTVRcYWV2ho+XjoSIjJahrbrAx19WTkY+SFJcZm52foaN\
            lI+KjI+errvIycs+PT4+P0tXY297hoaFi5CQj5CSprvI1tLPHSUuN0BOXGp5iJeOhYmNkZWVlq/I1uXc0yQtN0BK\
            WGZudoOQi4eKjpeho6e2xdDb29osNkBKVWJwcnR/iomJjI+erbK4vcPK0triND5JVGBtenZye4SHi42QpLnAycTB\
            xMnZ6jxHU19reIV6cHd+hY2PkavFz9rMv7/A2fJFTlhibHaBenN7hIyWmJuvxMzWzcTN19vgTlVdZW11fXp3gIqU\
            n6KltMPK0s7K3O/ezldcYmhuc3l6eoWQnKirr7jCyM7Pz9nj/+BgY2drb3J2en6Kl6Sxtbm9wcbL0NXW1+QyYGNn\
            a29ydnp+ipeksbW5vcHGy9DV1tfkMg==",
        ),
    },
    Vector {
        name: "grey_layers_to_lossless",
        how: "L: num_resolutions=3, quality_mode='rates', quality_layers=[12, 6, 3, 1], progression='PCRL', no_jp2=True",
        stream: "/0//UQApAAAAAAAYAAAAGAAAAAAAAAAAAAAAGAAAABgAAAAAAAAAAAABBwEB/1IADAADAAQAAgQEAAH/XAAKQEBI\
            SFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAFoAAH/k98ZABIf8uNg\
            n8SZhk4NIx3gVpbhAJ/RgPykwL+LUnZcVlp3fMCASvl4OxuupgeAocPBhAoIYDLkadFr0sPgO4YAHSE5OebVW7rs\
            tX2y2G2I7gl1bfD8g/5CH0GgAA/gXul1cLJHQTUcoyg/foKY0Bs2EUXAicWOTaAoXyM2J2bP4Hzt0uqlGJ63kCmO\
            g1fZeEBVO9rvzg0ODI/NapAPfoDggOH9aBD6kT6isOfxqmVr4rNX3HRhB/LhWtrDVNJQcirwChvJAt/WBzm15C9f\
            kkBQdw+Cq7frbNjQQu0a730EzoRGaL4F03+atcuQDYAGJoOhEDVgsKy/RsaPdsrfmMKocyickAll4/GkvULQImnG\
            51VK2wSG3rOsDGCmwIyjE7qEpCIRB9TTecXBFnGrv123q7wehXE1pePkL3Ki7v9/4r8q55GRafGUcaEZpQUCcu6X\
            RmLEChlUXM//2Q==",
        size: (24, 24),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "rgb_tiles",
        how: "RGB: num_resolutions=3, tile_size=(8, 9), progression='RPCL', mct=1, no_jp2=True",
        stream: "/0//UQAvAAAAAAASAAAADwAAAAAAAAAAAAAACAAAAAkAAAAAAAAAAAADBwEBBwEBBwEB/1IADAACAAEBAgQEAAH/\
            XAAKQEBISFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAABjAAH/k8+0\
            HAhgCgVFeRrH1AoCM7p7f8fUCgjrznt/wfOFg+cJA+cGEVU2c8cMYrvCDEOfgIDA+QTB84mA+QMAFytTUdZ/SySj\
            Htc1NOvG29C/GqJnF/9/gID/kAAKAAEAAABlAAH/k8fUDBLn+Uk6l8fUCgIzunt/x9QKCOvOe3/D6gaH1AsD5wgE\
            MY6e6n8FHbNYfwUUhL+AgMHzi4PnEwHyBRe9ZL1V4N+3rDbPDxakO4YaB1Q0Fq5TGr+AgP+QAAoAAgAAADcAAf+T\
            x9QICqFV58fUBgKGM8fUBgk+R8Hzggp9gIDAfCHB84MAFBnNBLnqgID/kAAKAAMAAABVAAH/k8fUBgb938fUBgJF\
            V8fUBgj9b8D5AUPqBYPqBAsPBUo0Wz8FFNONgIDB84iD5xEB8gQPhB33GnI2jwtmSum32cDXEfMdv4CA/5AACgAE\
            AAAAVAAB/5PH1AYCob/H1AYCRVfH1AYI/W/A+QFD6gWD6gQCBweZylVDB/d+b4CAwfOIg+cPAfIEEUwmL2leXn8Y\
            L5bJ0Ck2EsXeV4CA/5AACgAFAAAANgAB/5PPtAgEr8fUBALPx9QEBX/B84MFa3+AgMB8IUD5AcAIQAI3DAOlDYCA\
            /9k=",
        size: (18, 15),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_tiles_with_offsets",
        how: "L: num_resolutions=3, tile_size=(12, 10), offset=(7, 5), tile_offset=(3, 2), progression='PCRL', no_jp2=True",
        stream: "/0//UQApAAAAAAAiAAAAGQAAAAcAAAAFAAAADAAAAAoAAAADAAAAAgABBwEB/1IADAADAAEAAgQEAAH/XAAKQEBI\
            SFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAABBAAH/k8+0DAW978D5\
            AcHzhYA6EAn/fwscJZJ/DiHA+QNA+QTACIAVj4cN0R8JxuCAMxcXQAMff/+QAAoAAQAAAFAAAf+Tx9QICDibj8D5\
            AcPqBoHzhALtbwwv+YPZMQw1ItnB84qD5xkB8gYW05ItXCtAlPDzBwbn1CmerEcVhXZ/HoH6ctKz/5AACgACAAAA\
            RgAB/5PD5wYCBz/A+QFD6gWB84MEPwwrhnuvDAfPwfOIg+cTAfIFFnXaw8KckFYHWgq6jpBjjX8egdizg/+QAAoA\
            AwAAAFUAAf+Tz7QcBYnYZMBjA8HzhYfUCQHyBBG+Rat8DEgdhgDm/EfB84qD5xsD5w4a2KjqbuK3+4JPBzaOtJot\
            R01+45/7zx5/0ZIdDoP/kAAKAAQAAABuAAH/k8+0KBprrjsFmHMf27/B84mD5w0D5wwMx49DRWEllx8Kdtk+KZ8L\
            b7C0kofB85GH1CUD5xIfnUtaDa0JyiP8O04mANT81jHhrsMMJg9jmu6lLa19kZUL3zuhZ29RGXKI9v+QAAoABQAA\
            AFMAAf+Tz7QgDGgtlMYtXr/B84OD5wkD5wYNZYgK+4n3C3R/wfOMh9QXA+cOH8HqnpCs8pXfgJW3In73bd/xvEgH\
            Ln8xx3Rpnk3f/5AACgAGAAAALwAB/5PH1AYGSb/A+QFAfCEACm8IX8D5AsARQAhADBtX7x8Cfwf/kAAKAAcAAAA5\
            AAH/k8+0EAzlp0TA+QHA+QHAHQgLqqcJWn8Of8D5A8ARQAiAETOUR7yt7wJ/AWv/kAAKAAgAAAA5AAH/k8+0DAJF\
            C8HzgYfUBwfUAgQKdB8H35hMHzg4/ACAGQr9bvFJff9/DiSXEI//2Q==",
        size: (27, 20),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_precincts",
        how: "L: num_resolutions=4, precinct_size=(16, 16), codeblock_size=(8, 8), progression='RPCL', no_jp2=True",
        stream: "/0//UQApAAAAAAAdAAAAFgAAAAAAAAAAAAAAHQAAABYAAAAAAAAAAAABBwEB/1IAEAECAAEAAwEBAAERIjNE/1wA\
            DUBASEhQSEhQSEhQ/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAACJwAB/5Pf\
            gCgHirDKZc+0FA/HxJtTx9QGBrd/z7QMCslZw+oFh9QLB9QKDkAqwX8MK5ROrwQwR7+fw+oEg+cJD7QUBKJb5AS4\
            Ml0PcLRae8D5AUHzg4PqAwBPAxF/CnKPx9oHH2gcPtAwDANPC5oIAtNfw+oOh9QdA+cYHRlP8COeMLoFBNTAuH8J\
            9PxkPpYpxrYBO8fEhwrHRk6jvcpBlMWHS8PqDI+0Qh9oYBf4T+ipSkcjaf0IfyRxuUD93LBjvLQg7e1oW1Efn2hx\
            N3p3p0LFmL/B84iD5wkD5wgNkB+JYpZbPwlq1kcJatftx9oPH2gsfgCgENM4r9bO7QxwI0N5DfuF+c/B86GD50MB\
            8hcjWpwLrqZQNGjjOm85EGL4Ys4E5Ln6OG9JdVXF8aeULJcey+Be/stWLWv4lL1lJQENrB8sWDhX5yDlpukgSP8+\
            ItcafG4vKCSMRd5zWgfWcUNHMA3b6u4HP8HzmY+0gh9ooBkYndpKq1lTwJLB4ONfqEyF9gYGSlP3QXxXvxKkqLcN\
            7GEQ7+q2jxNwbbAlwPeA8S+SwYN9l/PLv03RrjxMw9taUOtADucukHql1yO/wfOOg+cbAfIHEyd8lqk2/q363iiy\
            Aw4YK+z8lgTVOlkZ+pJ/Eq5QoFUg3c/AOj7RGPwDACUUYLU3IygNmdibr1gTJKqJsK+1iYPJ6evOHlgERR8pzb4k\
            QIv9yMc5Xif/2Q==",
        size: (29, 22),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "rgba_cprl",
        how: "RGBA: num_resolutions=2, progression='CPRL', mct=1, no_jp2=True",
        stream: "/0//UQAyAAAAAAAMAAAACgAAAAAAAAAAAAAADAAAAAoAAAAAAAAAAAAEBwEBBwEBBwEBBwEB/1IADAAEAAEAAQQE\
            AAH/XAAHQEBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAFeAAH/k9+A\
            8BIehCaXkOUHO/7I3bGzXmqagWLel8Oo+1g0U53kDcHzkIPnIwHyCiNbGVMstUpl0T5uhpA8on8ey+IE9/9qsHSh\
            LnzElSPBvxp8bkwPaqgfHX/PtHQQ2x9S4LwdPW9Gy+uSPQSOQaD/HI9x0DMiQLVEncHzkIPnIwHyCiNbGVMstUpl\
            0T5uhpA8on8ey+IE9/9qsHShLnzElSPBvxp8bkwPaqgfHX/H1DYQ2wo25F9DYbOgZDjA8t/gbBrDCXESQBrZ21vB\
            85CD5yMB8gojWxlTLLVKZdE+boaQPKJ/HsviBPf/arB0oS58xJUjwb8afG5MD2qoHx1/z7R4HzBUyBgIJOZMVUav\
            Q5NF/G5MKgaFwRmKtwoVVoDfwfOQg+cjAfIKI1sZUyy1SmXRPm6GkDyifx7L4gT3/2qwdKEufMSVI8G/GnxuTA9q\
            qB8df//Z",
        size: (12, 10),
        components: 4,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_alpha",
        how: "LA: num_resolutions=2, progression='RLCP', no_jp2=True",
        stream: "/0//UQAsAAAAAAANAAAACQAAAAAAAAAAAAAADQAAAAkAAAAAAAAAAAACBwEBBwEB/1IADAABAAEAAQQEAAH/XAAH\
            QEBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAC/AAH/k9+BCBIeRLNL\
            96/IVFvds7rmfWaNVKzjerxVIi72RtA9aDYiEc+0iBDbHiUaHBuuKx5dSvFAgV6Tp1nL3FokxhLOKc5WJE5UTm3B\
            85KD5yEB8gkjWp41ixpfMCBmmeqocYwu/38ey+DNB1p+2ySNM2/PyUl/GnxuLzLumNEFwfOSg+chAfIJI1qeNYsa\
            XzAgZpnqqHGMLv9/HsvgzQdaftskjTNvz8lJfxp8bi8y7pjRBf/Z",
        size: (13, 9),
        components: 2,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey16_reversible",
        how: "I;16: num_resolutions=4, no_jp2=True",
        stream: "/0//UQApAAAAAAARAAAADgAAAAAAAAAAAAAAEQAAAA4AAAAAAAAAAAABDwEB/1IADAAAAAEAAwQEAAH/XAANQICI\
            iJCIiJCIiJD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAG0AAH/k9/4kHAH\
            raiLdyGJBq9vHa70+8H/QAJh/0GDIP9gwSAOPJOMmZDXusMPpEKjK+WeKdNWASUEpKP14Wg8nJ/D/wMPw/8DDsD/\
            YALgHRlUl0hlcG3nwMxdDUG4CCVxKOE597GXNNz9hKd81wzaV7TO68x/5r6p7AfdVi5N0E6UelsQVodPh4x/C6CN\
            XFXEoBGU9mhwir7cSoyHLoslQX/B/0AV4P9gDDAf4RQjWpvj2KNWr3VDfwsCySWkaZ7UwdHGr7NhkcDEHepZZ/6B\
            RhtpGLMGx4ob7SbVnalK1jyLPLjTaxeH2wOLWgrYxPt8xTwagh0wqEoHT4pMyQFqy9HWmD8ey+B/XTwCxuq5vHjS\
            hRi5yC/OK0fjr2Fr/FuGmE852FqQKgDafKXRW0oN3CAhj6RP2aAKlm89ivJBQdalrhOqwi7Wo0Y+2TX82/nr0zCD\
            +fSn6Hl0dmcKosTEvdSrsoufGnxuLyggYfSb+YAA1QUNTzRXYCSesv7cRaJrNYYb8/FoUCYB8NY7Xz8smUgkp+Ko\
            /oOK+gdvPupVf5I0lJgBAcKf+ew5/9k=",
        size: (17, 14),
        components: 1,
        precision: 16,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey16_irreversible",
        how: "I;16: num_resolutions=3, irreversible=True, no_jp2=True",
        stream: "/0//UQApAAAAAAAQAAAADAAAAAAAAAAAAAAAEAAAAAwAAAAAAAAAAAABDwEB/1IADAAAAAEAAgQEAAD/XAARQp9S\
            kAWQBZBHl9OX05di/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAABbQAB/5PP\
            /HhwBqXTXQ8QOWNLd7pNWcLaDpORLaRQjljGcWO0FsH/QYYgf+ADED/wAXAQQRcHmLHc6s4fVoLFJIlHcuWxjJcM\
            SP0LoInHbjPs74ulR92NnOe3jzNCuqE/ZH8L/3XXcNHn7wHXIKf/UUpoSh0Xb8gOf8D/YAoQP/AE6A/wgiQDQwzv\
            j+24i7iav8Qql0J5pZsC85ISj2caqMn7xc2ffREgP7gItkjx0RDAGA5fouAJt7f6T2yU58jznizvkAgclu/3Z0Kd\
            TemDN0vSTWQ/JAKZ8hagWsp8bFdEx0+0gQettrAlVObRGjbA+NUT6JjIdBWQ0j4ltGpDWU2CFH7DL9xF2L9rNIso\
            O4SfWc6Ln6r/djDLlFet9HoYUi9PGnxuLzlrQIS8UxTiNOF+vGkGRTDF/yprifJgRw2ZXKKBCu2OHis5L1lRLYAW\
            OLAGfqA9czNkcifwrxtdtxRmhn//2Q==",
        size: (16, 12),
        components: 1,
        precision: 16,
        signed: false,
        samples: Some(
            "AAAFAQoBDwMoBC0FMgY3B1AIVQlaCl8LPAxBDUYOSw8DAQgADQMSAysFMAQ1BzoGUwlZCF4LYwpADUUMSg9PDgYC\
            CwMQABUBLgY0BzkEPgVXCl0LYghnCUQOSQ9PDFQNCQMOAhMBGQAyBzcGPQVCBFsLYQpmCGsHSQ9ODlMNWQwgBCUF\
            KgYwB0kATwFUAloDNww9DUIORw9hCGYJbAlxCiMFKAQuBzMGTQFSAFgDXQE7DUEMRg9MDmUJawhwC3YKJgYrBzEE\
            NwVQAlYDXABhAD8ORQ9KDFAOagpvC3UIewkpBy4GNAU6BFQDWQFfAGUAQw9JDk4NVAxuC3QKeQp/CEAIRQlLClEL\
            Lww1DTsOQQ9bAGEBZgJsA4YEjAWSBpgHQwpJCE8LVQozDTkNPw9FDl8AZQBrA3ECiwWRA5cHnQZGCkwLUghYCTYO\
            PBBCDEgNYgJpA28AdQGPBpUHmwShBUkLTwpVCFsIOQ9ADkYNTAxmA20CcwF5AJMGmQagBqYE",
        ),
    },
    Vector {
        name: "rgb_jp2",
        how: "RGB: num_resolutions=2, mct=1, no_jp2=False",
        stream: "AAAADGpQICANCocKAAAAFGZ0eXBqcDIgAAAAAGpwMiAAAAAtanAyaAAAABZpaGRyAAAABwAAAAoAAwcHAAAAAAAP\
            Y29scgEAAAAAABAAAADZanAyY/9P/1EALwAAAAAACgAAAAcAAAAAAAAAAAAAAAoAAAAHAAAAAAAAAAAAAwcBAQcB\
            AQcBAf9SAAwAAAABAQEEBAAB/1wAB0BASEhQ/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w\
            /5AACgAAAAAAXgAB/5PPtFAQ2xcMDRISeX5CCl9tsOoY18qTP8fUEhQAWI8zQAwkI8fUEhFQUI8zQAwkI8Hzi4Pn\
            DwHyBCNfunD8JvhZWiGCJN8VVtkzSB+INZqAgP/Z",
        size: (10, 7),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "grey_packet_lengths",
        how: "L: num_resolutions=2, plt=True, no_jp2=True",
        stream: "/0//UQApAAAAAAAOAAAADgAAAAAAAAAAAAAADgAAAA4AAAAAAAAAAAABBwEB/1IADAAAAAEAAQQEAAH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAACXAAH/WAAFADRO/5PfgYgS\
            If5zUSNNYLuxOlgUdihKRMhsYstRiscQXJ/gXDdg+HU8tvAZTCNgKh8+RMusI6WfwfObg+c3AfIPI1qbk8I4PsXV\
            +HjsdIja5LSn9OyofiDR8a4PHsvgXVVchR3Gbe/kT4T2iYY6mVF5Sh7xfGhZGnxuLzHrKm4sHKP4nDkf/9k=",
        size: (14, 14),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "signed_12_bits",
        how: "nres=3",
        stream: "/0//UQApAAAAAAAQAAAADQAAAAAAAAAAAAAAEAAAAA0AAAAAAAAAAAABiwEB/1IADAAAAAEAAgQEAAH/XAAKQGBo\
            aHBoaHD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAEJAAH/k9/gaBIPZNCB\
            ZQWmgn0yCAS8XbKemwR3upy7ZLnvw/YWg/MQgfmIgB0ZVJdIGX6/OpJdYaqfhuARmJRCd78LoIeUeX0AnL/WUWQ+\
            QTnbC6COIiDXciry2WMhfU1DWb/B+ZvB+ZnAfgUgI1qb4+KaQOzf1ebntr4qM7y5QFAwtIYBzK1KEb0NLHthqDlR\
            pdUTy5tEVeUDIcN47qiNULE9fx7L4GyWKLFZUm8y0gtrGFsj+o8ZcWx4+1qLh9N4nEHK4A6ZVLs4SkPxj7TSEPZ9\
            TcrkHxp8bi8wlXNhjJkH5CmG3eHsAQbx+D2mbUrDKloNH0q3aJN8DcfNAQ2L/9k=",
        size: (16, 13),
        components: 1,
        precision: 12,
        signed: true,
        samples: None,
    },
    Vector {
        name: "signed_irreversible",
        how: "nres=3, irrev=1",
        stream: "/0//UQApAAAAAAAOAAAADAAAAAAAAAAAAAAADgAAAAwAAAAAAAAAAAABiQEB/1IADAAAAAEAAgQEAAD/XAARQm9S\
            YAVgBWBHZ9Nn02di/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAAAwgAB/5PP\
            8CgGryWCR6MbVW/1Mzd0hRgtbYbcf8H4BcD7Q6B9oUAQQBAd05l8m1XKHwughNrEX/uiMjEmRwy3C/9zwwm2gL4I\
            w8D7SeB9pJAfUNgkA0Ki+nC35ckh2gOeJNwDjBWUNgTg3LATX/eJgdbAoyHAyhxtim8kApadjbLPYHjNru/oKg9s\
            upJnzvrL9RVdo0xUzH3BV09KcD8afG4vOXRgh05Vo4K0YYvqAyaDcVKOatE51ff/2Q==",
        size: (14, 12),
        components: 1,
        precision: 10,
        signed: true,
        samples: Some(
            "AAAAFQAqAD8ApAC5AM4A4wFIAV0BcgGHAP0BEgANACAANwBKALEAxADbAO4BVQFsAYMBlgENASAAGgAvAEAAVQC+\
            ANcA6AD9AWYBgAGQAaUBHgEyACcAOgBNAGQA0ADjAPkBDQF3AY4BoQG0ATMBRgCEAJkArgDHASQBPQFSAWsA6AEB\
            ARYBKwGMAaEAkQCjAL8A0wE1AUgBYwF2APkBEAEnAT4BnQG0AJ4AswDIAOEBQgFbAXABhQEKASMBNAFNAbIByACr\
            AL4A1QDtAVMBZgF9AZQBGwEyAUUBXQHDAdoBCAEdATYBTwDIAOEA+gETAWwBhQGaAbICHAI1ARQBLAFHAV4A2QDw\
            AQsBIQF9AZQBrwHGAjECSAEiATsBUAFoAOYA/wEUAS0BigGnAbwB1QJBAlsBLwFGAV0BdADzAQ0BJQE8AZwBtQHN\
            AeUCUwJq",
        ),
    },
    Vector {
        name: "one_bit",
        how: "nres=2",
        stream: "/0//UQApAAAAAAAhAAAAFAAAAAAAAAAAAAAAIQAAABQAAAAAAAAAAAABAAEB/1IADAAAAAEAAQQEAAH/XAAHQAgQ\
            EBj/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAACUAAH/k9bYCefBnetGe30Z\
            gUYTK4sUbAENJGJZQ9HZviZf3aC69O0oNuC3dqyzTSxUEESHTRjaJQFgKMdVszkT6ybnqq5iz7lr7uYO1qmUqRfG\
            jxPYS/9TByzq5Rs0RIKVNVw6SH8Q4qlAkHFpnfQebOO+I0i+XHpK1aJq/d0dTnrPCh+CVvvaUZr7/9k=",
        size: (33, 20),
        components: 1,
        precision: 1,
        signed: false,
        samples: None,
    },
    Vector {
        name: "bypass",
        how: "nres=2, mode=1, cbw=32, cbh=32",
        stream: "/0//UQApAAAAAAAUAAAAEAAAAAAAAAAAAAAAFAAAABAAAAAAAAAAAAABCwEB/1IADAAAAAEAAQMDAQH/XAAHQGBo\
            aHD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAGxAAH/k9/h61atWrVqlSAS\
            Lhb5qJGmxS+Na1jGYl5GIxA2mBzWHtC1blPmATN5AKWrczmoAYjUWv9/uYFVUcMT24YZxUX/fxIi8uT4e6+ibHyV\
            /3+wEISNMyQLUEWyFf9/QCSqbfcjTZ37far/f96yM2YtOwWBk6cq/38TXhdSfAdPgmpc/39ooXwrgVyoS2XN/3/B\
            +ZulaxYrUH5mqVrFitQH4EbNnDyAI1qcnTOAdSlN9B1snAacTc5+chs7JLyiuGOfAAAAAAA0VfbmyP9/GCQPYAQG\
            JVUG5rD/fwmmBoqMwWCYAEHICv9/PG6ekFFxmAYKz58V/3/lHgMdmvACJfgOAf9/HsvgaVEzlcN+i3X4LscAYUCq\
            Db2GQJzvh38AAAAAABp8l2OF/38DYDBCASAy+SRHoP9/EZGw4ksgqICQ4OKF/39tzI0oUVElxHY/oJX/f+NTIlXA\
            paB2iRiJ/38afG4vKDoyxkvZGMcf3nb/fwPYIVAAoTD3gBBKT2MAlgBIADBUp0CFFQGAf42b2z/lHu+5dg//d/33\
            d/9v/3/wbrbtAv9//9k=",
        size: (20, 16),
        components: 1,
        precision: 12,
        signed: false,
        samples: None,
    },
    Vector {
        name: "reset",
        how: "nres=2, mode=2",
        stream: "/0//UQApAAAAAAAWAAAAEQAAAAAAAAAAAAAAFgAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAQQEAgH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAADvAAH/k9+DCBIzV43T89xn\
            xDMdZb3/Z7AhbvOKDjnp81DAogWOJ2qR+MQe921BQxpKStzFt4jGY5no/kpWyEtXeHx0+TEkcnl6MiNKtoKtF8JZ\
            60BzICT6j0Fi9zDhYkHjKoMWj8rLLH/B866D51UB8hwjWpwjvQkqd0/0MuPPs+/rkCDnyPvRa0JG4YJ2eGNVHWXk\
            LUbW9pnLRWiMDo43HsvgaVqEY5d5kUTKIr5aUhgksyTEdFLDx34XqYd0cZRVWeSERbR28NmvGnxuLygmdfKqFRk1\
            ivuhN5SfJXaQT6VWlZeKP//Z",
        size: (22, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "terminate",
        how: "nres=2, mode=4",
        stream: "/0//UQApAAAAAAAWAAAAEQAAAAAAAAAAAAAAFgAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAQQEBAH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAE1AAH/k9+ESirEawK0SYRY\
            Q4QSNz+5NRI0f1C+aap/OSiCRCROA7EXJpvVIA7V33GJyOU+YBnHBAPI0R6/HubAVOd6mKmYW/9/uwSAB4KD4e2y\
            aqR3J0d7X/9/5R+nlI673i8Ie+20aAf/f4eE7MNB4xUC1pDqMc//f8HzzoVIpDBK5QfPSpMSETE6lAfJWJERFxCA\
            I1qcI70JKhX9A39Izwd/MLEbRgUxUV/wzIMfs+umMJf/f7+bi3Ad75Yyf/9/C8Erhz87nl++jo3v/38ey+BpWoRj\
            l3swyavaHxYpLK1kmuTfYn9pG642/3//fwDIMPAha/9/BOcu3eQ8C4dlp/Nf/38afG4vKCZ18qoVD9f/f/9//3//\
            f/9/A47FNcLecQT+v/TcMKf/fy//2Q==",
        size: (22, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "causal",
        how: "nres=2, mode=8",
        stream: "/0//UQApAAAAAAAWAAAAEQAAAAAAAAAAAAAAFgAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAQQECAH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAADrAAH/k9+C2BIx9uTUSNOC\
            zCW1FsKE5WFa69HRhA3Luo/2L2Yl5HKfMAzjCgtVx1zs0YCpzvUxUzC4xc4Ulwv4e2yaqR3J0d7RsrBGHXe8XhD3\
            22jQDzAVfFDQeMVAtaQ6jHPB86+D51cB8hwjWpwjvQkrKWL7ttvW+e8nUs2NIIBqpdPB4JVKlswPne+WMjv3GdrH\
            c/q99HRvfx7L4GlahGOXeb8ur2hCJk5YyXXJnMJamuNyDvGHgQta/d1oTkPA02zZ/NcafG4vKCZ18qoVFhmhtAK/\
            KGglTBf3T6+4F2Mv/9k=",
        size: (22, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "segmentation",
        how: "nres=2, mode=32",
        stream: "/0//UQApAAAAAAAWAAAAEQAAAAAAAAAAAAAAFgAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAQQEIAH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAD3AAH/k9+DABIytfNNRI02\
            xY01SNVfwSISJ5Pwo6Qsvtvk0Y5e3ZzM5T5gGcYwkf9l52jOjAVOd6mKmYXEulRDK7L+HtsmqkdydHe1lcXyzDrv\
            eLwh77bRoBz7GNETQeMVAtaQ6jHPP8HzsYPnXQHyHiNanCO9CSsjcZ3u/PQhrzBCmlYQHpqWamKg2CVSxwGIHzvf\
            LGTCuiM8RB53V76OjfAey+BpWoRjl3yeuj1ooQiZOWMl1ycAgTtTXG2GlbGHgQtgkhlO2uQ8DTbNn82CGnxuLygm\
            dfKqFRJH/OZXYKZfEj2CTLffrvAebZq//9k=",
        size: (22, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "all_styles",
        how: "nres=3, mode=63, cbw=16, cbh=8",
        stream: "/0//UQApAAAAAAATAAAAEQAAAAAAAAAAAAAAEwAAABEAAAAAAAAAAAABCwEB/1IADAAAAAEAAgIBPwH/XAAKQGBo\
            aHBoaHD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAJeAAH/k9/hIplFpMlk\
            slkslkslkBInsC0A+sTM3MMNDM5vOJNGAa4UlcVb1bZCeJRCtsXJKIm2FemUCrbKf/6etioCbwW2KspUCLaVzS+M\
            tsP2NlwlMlkQiEQiEQw/YoSyUiWQyGQyGQzA/NSSkSiUSyWSyWQdIR/6Co0ABB4+wn8gCY+2FD527e621bMYiLaJ\
            BRMqtiD81qq2ngXJqrZJbd6qtpKtviq2Cg/XA8/UAGWxkCiOtuy6cfG21eGYirbQB1W2IqR1ttVJNbYYJkW2cqi1\
            tgrHRkghoni2W0YVgLZlvdC2eEJYtiW6GSq2ymfc1bYqBlNqtircbmq24P5zmLEgioqgsgsoo4nA34ISSUSSSSSS\
            SYPzoQXJRFhVRZRZhWBORgPwqIRIRUhkhdBVShhAI1qcW67Y6HORqWcXKb5PaQKgi0bkJqe2qceIP3ihtgAAAAAA\
            NFVubLYYJA9gBAYlVW5rtgmmBoqMygsEwCDGtjxunpAouMwwRnxqtuUeKgY7NeBMrxHitgvwTvp8FUB8QAhmg7y2\
            0KW2xSW2FVa2FQC2HsvgaVEtusslT8JfdQwYQJZG3Dmd20O0lsPGtqjMZgag5Xa2AAAAAAAafJM3hbYDYDBCASAZ\
            fJM20LYRkbDiSwUVEBIcFlC2bcyNKiooqJLyejuR1bbj6epEq4FKgf8bOrG2GnxuLygzfyXvuJh96FuYfehbaNWd\
            1UXHdacD2CFQAKFhvYIIKcVjAJYBIAMqVKZQRUABgAMZgpR7vtKlCGb/d/33d/9+9f9//3//fbb/2Q==",
        size: (19, 17),
        components: 1,
        precision: 12,
        signed: false,
        samples: None,
    },
    Vector {
        name: "bypass_and_terminate",
        how: "nres=2, mode=5, rates=4,2,1",
        stream: "/0//UQApAAAAAAATAAAADgAAAAAAAAAAAAAAEwAAAA4AAAAAAAAAAAABCwEB/1IADAAAAAMAAQQEBQH/XAAHQGBo\
            aHD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAHJAAH/k98RUqqMEi8/uTUS\
            NH9bHyxCTf43A7ETRjNf1Ff6gPZiKHGKpapOAf9/aBRatzOagBAoasHVZsHWZgAjWpwzxxyld39LRRsAnx7L4Glf\
            UDC/HXMigsmA/gIoIZIZIZIJIJIJIP9/thVVVHDE5sYnIP9/EiLy5PhxngXe1f9/hQQhI0zEI7ILCv9/pQElU2++\
            Nf9a8v9/esjNmL3coJdN/38TXhdSegloHHX/f2ihfCuBXkcT6f9//eUSisWitUyXX3yIRKSKSqSMRuRQUB+FAkRE\
            RkUETGTILqTcnyBTzF//f/9/bhDNw/9/AAAAAAo0VX1l/38YJA9gANUlVX1V/38JpgJUbQsEwERK/388bp8KKLjM\
            KbSS/3/lPAY7NeCScPX/f/t45Ldpd1B//3+Mw8kW83s//38AAAABGnyXcsH/fwNgMJCiGXySItT/fxGRsVQVEBIM\
            lhj/f23MkiiokvJmd2L/f+PlRKuBSoG0kyj/fxp8bi8oMiK/s/9//3//f/9//38E/GsauP9/A9ghUAChg8EISv9/\
            YwCWACACVKaA/38BgBvG8aqUe786B/93/fd//zX/f/1laP9//9k=",
        size: (19, 14),
        components: 1,
        precision: 12,
        signed: false,
        samples: None,
    },
    Vector {
        name: "start_and_end_markers",
        how: "nres=3, csty=6, tw=11, th=13",
        stream: "/0//UQApAAAAAAAUAAAAFAAAAAAAAAAAAAAACwAAAA0AAAAAAAAAAAABBwEB/1IADAYAAAEAAgQEAAH/XAAKQEBI\
            SFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAACTAAH/k/+RAAQAAN+A\
            aP+SEgzt9LqPGghbBGDJXf+RAAQAAcHzi4PnEQPnDv+SCsa8JcUidJAAe3cLtFLiscjsPwug/KpF0lH/kQAEAALB\
            85KD5ykB8gv/kiNa6eus0QGIJpmF5ufP7YV+nx7L3vV2miqYVJpIaGwQ6sA3aapPGnxuO3iR2vCBuVf/kAAKAAEA\
            AACFAAH/k/+RAAQAAM+0JP+SEf9iz2eHp7sI/5EABAABwfOIg+cPA+cK/5IRekCu/Kr6fwuyxNSD/38LvtA3Gv+R\
            AAQAAsPqE4PnHwPnFv+SE6oDBEVohNB9F3Gm78NHCl4ifx7S0DUfiJZ2SwCE4OW7fw9GL3tS5scV4OUz/5AACgAC\
            AAAAZwAB/5P/kQAEAADPtBD/kgdDpz//kQAEAAHA+QFD6gaD6gb/kgnPDk1EnK9jDnuLgmF//5EABAACwfOHg+cb\
            AfIG/5IeEk6j9DpoJfw4QNJNcv9ckKxNPyBG+W83mP+QAAoAAwAAAF4AAf+T/5EABAAAx9QG/5IK/FP/kQAEAAHB\
            84KH1AsA+EP/kgqPDjQ2bD8G6lf/kQAEAALD6gqB8geB84X/kgP6R9LkzdJiVocV7nb4CF57D3wpd53/2Q==",
        size: (20, 20),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "tile_parts",
        how: "nres=3, tp=R, prog=2, tlm=1, plt=1, mct=1",
        stream: "/0//UQAvAAAAAAAQAAAADwAAAAAAAAAAAAAAEAAAAA8AAAAAAAAAAAADBwEBBwEBBwEB/1IADAACAAEBAgQEAAH/\
            XAAKQEBISFBISFD/VQATAFAAAAAAPgAAAABIAAAAAGz/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24g\
            Mi41LjD/kAAKAAAAAAA+AAP/WAAGABQKCv+Tz7REEP4gjTrbyyVgs/CgZ+Ncr+vH1A4UAFJmdyEgx9QOEVBKZnch\
            IP+QAAoAAAAAAEgBA/9YAAYAMAEB/5PD6g2H1B0D5xgdGU/wI9KfUSEagUWzCfT8eT5Qhu+h/GCx55sKxqUSw0VR\
            dz3PLj+AgP+QAAoAAAAAAGwCA/9YAAYAVAEB/5PB856D5zsB8hAjWpwLrv9MNswBYnKLSzFivkpbUrum2xW8xQmc\
            iYcey+BuVpQ+EIAy+QanhnQTfQKZDkiX1IWm4MtLfxp8bi8xsMRdtO7Bc29RKAeAgP/Z",
        size: (16, 15),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "progression_changes",
        how: "nres=3, mct=0, poc=0:0:1:1:3:0:1;1:0:1:3:3:4:1",
        stream: "/0//UQAvAAAAAAAOAAAADQAAAAAAAAAAAAAADgAAAA0AAAAAAAAAAAADBwEBBwEBBwEB/1IADAAAAAEAAgQEAAH/\
            XAAKQEBISFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAABaAAL/XwAQ\
            AAAAAQEDAAEAAAEDAwT/k9+AgBIPZNCBZQWmgn6KES2dKyLPtEAQ/iDq8fyE2TaEGE4QEbOvz7REHzF52hzL2pOl\
            tXJn0lBDmX//kAAKAAAAAAFYAQL/k8PqC4PnFQPnDh1Psep89akMvC1nC7JTTs/Lo+sWYQugiHn5hdDB85uD5y8B\
            8g4jWpuT1okl1L3KquzGrhMTXiBpCoVCK12AH88ey+BbjKgt6jUI371cjXtS6jTKL6PUZxp8bi8w0SJMI0+APvd/\
            w+oLg+cVA+cOHU+x6nz1qQy8LWcLslNOz8uj6xZhC6CIefmF0MHzm4PnLwHyDiNam5PWiSXUvcqq7MauExNeIGkK\
            hUIrXYAfzx7L4FuMqC3qNQjfvVyNe1LqNMovo9RnGnxuLzDRIkwjT4A+93/D6guD5xUD5w4dT7HqfPWpDLwtZwuy\
            U07Py6PrFmELoIh5+YXQwfObg+cvAfIOI1qbk9aJJdS9yqrsxq4TE14gaQqFQitdgB/PHsvgW4yoLeo1CN+9XI17\
            Uuo0yi+j1GcafG4vMNEiTCNPgD73f//Z",
        size: (14, 13),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "region_of_interest",
        how: "nres=3, roic=0, rois=12",
        stream: "/0//UQApAAAAAAATAAAAEQAAAAAAAAAAAAAAEwAAABEAAAAAAAAAAAABBwEB/1IADAAAAAEAAgQEAAH/XAAKQEBI\
            SFBISFD/XgAFAAAM/2QAJQABQ3JlYXRlZCBieSBPcGVuSlBFRyB2ZXJzaW9uIDIuNS4w/5AACgAAAAAA1wAB/5Pf\
            gNASG05jaKyZk3ebK6eOpMkOW2cq5gc7bTvkp8PqF4fUIwPnHB0d8ujVLS0Zio46ciX0A6Ozy/3vNvQrCfv8pXvs\
            IlSLMmu4cMNKYq8Kx0ZILhHUfJ8ygdsRXMHzpYPnTQHyGSNanFuypigFFsIA13SSjF+gvIhVSZK0n2OG9LLRdqBb\
            TIYiGucey+BpUS0UbQhGwtDywdQdwGgFUHieVwKx2dpSbYQ256kqqF4frxp8bi8oM38l8ZK2jRORcHbU8/v/YvgW\
            /3//2Q==",
        size: (19, 17),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "subsampled",
        how: "nres=2, mct=0, dx=1,2,2, dy=1,2,1",
        stream: "/0//UQAvAAAAAAAYAAAAEgAAAAAAAAAAAAAAGAAAABIAAAAAAAAAAAADBwEBBwICBwIB/1IADAAAAAEAAQQEAAH/\
            XAAHQEBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAHXAAH/k9+DKBIy\
            W+zUSNN3GdNe2Tcn6sl3NjafY2zPLJaZ9vP6WIFLApcpOqarioaQFoH3Yh+MFy62Um2XPYlxFdRvyWZHtsltM/FJ\
            0e9FkzjHv9xPeQIpQu1iwufz8bSfdmzJ+HF+95DnWqOPz7R0ENsfUuC8HT1vRsvrkj0EjwYD+PWfzcpLwC+cqNHP\
            tMRHOo1+q/vLQXc5MAtbFyTfivGiUQngQsQJVT/tuj9qCZMS5tY6R9Q4MwUOaJ6L/10PwfO0g+dpAfIgI1qcJCFQ\
            aBaGGh90UAjpDoxGUkiMv2qHnztMYWCOihpnE2qJZ3hT41nXOoRvfEcTA036px7L4Glcf+UnGD9kMbVZk75YKzc3\
            vjYssfx7gLTjK/I4L7FqzuYSLZdF8dMshn9jxcESoKcafG4vKCZ20pKgKrUGLMVS9tX7LizhUoXB6PyQ2NCNzsHz\
            j4PnHQHyCCNd5pe0hZRd6bj3f2U1bx7L4W3wHjp2qNGCDzd/GnxuTKbxAfvB85qD5zkB8g8jW6vX5CHn2KDAq/nS\
            4SByKTt91FeZO8mwwx7L3mrtF6jqSafZMTEmbYJboUc3Nxu/6iSgjS8afG5AEXy3B9msHnnJ0QP/2Q==",
        size: (24, 18),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "guard_bits",
        how: "nres=3, guard=7",
        stream: "/0//UQApAAAAAAAQAAAAEAAAAAAAAAAAAAAAEAAAABAAAAAAAAAAAAABBwEB/1IADAAAAAEAAgQEAAH/XAAK4EBI\
            SFBISFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAACwAAH/k8D8BIASD2TQ\
            gWT1Rgt+mOjKQTU7Ln/AH1BsAfUHwAfOMB0ZT/Aj0p9RIRqA6pkJ9Px5Piu6nYq1FieAQ78KxqUSw0VRdz3PLj/A\
            D5zsAPnPwAPkJCNanAuu/0w2zAFicotLMWK+SltSuifWtcPbo44DHsvgXwH6yGrJPEqWA0GAez7Kkgh46Z0C1zjU\
            lhnhbxp8bi8ymdNifWKSWD2DICgBJ//Z",
        size: (16, 16),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "long_blocks",
        how: "nres=2, cbw=1024, cbh=4",
        stream: "/0//UQApAAAAAABGAAAACQAAAAAAAAAAAAAARgAAAAkAAAAAAAAAAAABBwEB/1IADAAAAAEAAQgAAAH/XAAHQEBI\
            SFD/ZAAlAAFDcmVhdGVkIGJ5IE9wZW5KUEVHIHZlcnNpb24gMi41LjD/kAAKAAAAAAHIAAH/k+/hRX8CMBIqwssk\
            EyfVKqVZI2h3HyfCffK4T5nG+YOgLyuFTeN9Y91OWDtjinS+zcFRGIRqXOxIIOtl6StMi/322qxFjT9kB+IzbuIX\
            sGgho+DhTIFwEdL7juobnJxJAx/bIanFb8ncCOb6ftJcOu95BebYx8uYVej62+L7A8SoAWDxXlosoDOgs2ZPxA81\
            MSz/G4Dp1m1g9vRqZ3DXTYx9yP3Ivfk2qV+E88UaTJMJHac35/BTvtF5+ClH4IB1pyrSnQkZIJbAxJCyJWY3X+Nj\
            ViGmVtrSJ7CEiUwTgXycym97RGHiOw3an1gdDVeQbF8wtNEGuacRxxz19Ifpsi3bAviJKmJm8d+LATKAnM+2fyy9\
            y5sRIf9MbKlkqV6E+dIf5qPT24m/cPkkQTmnh8KY4eAxjZGAcNHm+YNo2z+CaALasldqATS6D5ygkinxnl+o47hd\
            XFo6FBedwbq6ug6EXxXN+S4l8XjLo9hdiXs3Ya2xA7Au0/Suy3D03MIdiyQzhiKrPJomtqFoPPQ8kQmeIOKqNjM4\
            lWjIprsy+dMxVZEjpX0s9vWuF1Y9udsJ0rkAmdpan5eA5b//2Q==",
        size: (70, 9),
        components: 1,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "ffmpeg_yuv420p",
        how: "yuv420p: -pred dwt53 -tile_width 16 -tile_height 16 -prog rpcl",
        stream: "/0//UQAvAAAAAAAWAAAAEAAAAAAAAAAAAAAAEAAAABAAAAAAAAAAAAADBwEBBwICBwIC/1IADAACAAEABgICAAH/\
            XAAWIEBISFBISFBISFBISFBISFBISFD/ZAARAAFMYXZjNjAuMzEuMTAy/5AACgAAAAABPwAB/5PfaBAHI8+oCAl/\
            x84EBgAAAAAAAM+0Cj6gGH1AIASvAwkAAMfUCR9QLD6gQA+ZLJ0PVPXbjwOvSrPH1AUfUBQBCAMbBF8Dx9QFH1AU\
            AQgDGwRfA8fUGx9QfB84wB0ZT/Aj0p9RIRqA6pkJ9Px5Piu6nYq1FieAQ78KxqUSw0VRdz3PLj/B8gOD5AcARAge\
            HwmmVwq/wfIDg+QHAEQIHh8JplcKv8PnOw+c/A+QkCNanAuu/0w2zAFicotLMWK+SltSuifWtcPbo44DHsvgXwH6\
            yGrJPEqWA0GAez7Kkgh46Z0C1zjUlhnhbxp8bi8ymdNifWKSWD2DICgBJ8HyB4PkEQBIFyxYJ75HPwx4BcyH+za/\
            FjR5L8HyB4PkEQBIFyxYJ75HPwx4BcyH+za/FjR5L/+QAAoAAQAAAKkAAf+Tw+cEAr/D5wQAf8D4QQfPtAgEF8Pn\
            Bx9QHD6gIAFevwrovwV7w+cCBcPnAgXD5wkfUEQfODAQL5zJD0iq2QQ/DsEQMtXB8gKHzgwCRwRIf8HyAofODAJH\
            BEh/w+cZD5x0D5BAGRuRHx9T/fAswX+cAzN+nLpSJIgnzOTAM58V2NCph4umP8Aih84QDn8PIMcFwCKHzhAOfw8g\
            xwX/2Q==",
        size: (22, 16),
        components: 3,
        precision: 8,
        signed: false,
        samples: None,
    },
    Vector {
        name: "ffmpeg_grey_irreversible",
        how: "gray: -pred dwt97int -tile_width 64 -tile_height 64 -sop 1 -eph 1",
        stream: "/0//UQApAAAAAAAUAAAADwAAAAAAAAAAAAAAQAAAAEAAAAAAAAAAAAABBwEB/1IADAYAAAEABgICAAD/XAApIn8g\
            fuB+4H6gdvB28HbAbwBvAG7gZ1BnUGdoUAVQBVBHV9NX01di/2QAEQABTGF2YzYwLjMxLjEwMv+QAAoAAAAAATQA\
            Af+T/5EABAAAx/gD/5IIeX//kQAEAAEA/5L/kQAEAALD9gL/kgCf/5EABAADwD5wMPzA4H2gQP+SAAJ/CQgv/5EA\
            BAAEwfaDQfaDwPqBQP+SDh/yg9N/C/kjCT7pwwLQXrVv/5EABAAFw+oQh9QnB848/5IdG3BF0tOVz2awuqs8fpKX\
            CukThHOijrwer3BJpytkw3l6fwrGpUdlU+7r8muX2O0gf/+RAAQABsHzsoPnVwPkKv+SJANDrUGeDPvP5gRyN1ah\
            +j2Y6oWTZNG48bw5Tq7uxBGkT0cJI+weGrEflfDjU2H2qb8kAnY6FEpxofgPpMu8Tts8EiEreO4z2yfe8DrDS8L8\
            hPuo5MEsjLtMf7h/GnxuLyg4A1egHVLKZUbNl7SLk1yn/9k=",
        size: (20, 15),
        components: 1,
        precision: 8,
        signed: false,
        samples: Some(
            "AAQKDyguMjdPVVlgPUJGS2VqcHQDCA0SKzE1OVJZXmRARktPaW50eAcMEBQuNDk+Vl1iZ0VKUFVuc3l+Cg4TGTM3\
            PUFaYGZrSU1TWXJ3foIhJSsxSU9TWTY8QUdgZmtyi5CXmyQpLzNNU1hcO0FGS2VqcHaPlZygJisyOFBWXGA/RUtQ\
            aW51fJOaoKQpLjU6VFlfZUNITlRudXl/maClqkFGS1EvNTxBW2BmbIWMkZh2fIOHREpRVjQ6P0RfZWtxipCXnHuB\
            h4xGTVNZNz1DSGJpbnSOlJmgf4WLkUpQVlw6P0ZMZ21zeJOZn6aEiZCVJSsxOFFXXmN+hYuQcHZ8g5yiqa8oLjQ6\
            VVthaIKJjpV0eoCGoaausywxOT5ZX2Vrho2SmXd+hYumrLO4",
        ),
    },
];
