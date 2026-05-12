from shutil import copyfile

from numpy import load

chan_name = ('C3', 'Cz', 'C4')
type_name = ('left hand', 'right hand', 'feet', 'tongue')
s_name = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")
for s in range(1, 10):
    for s1 in ('01T', '02T', '03T'):
        y = load(f'D:/BCIIV2b_3chan/B0{s}{s1}_label.npy')
        for c in chan_name:
            for i in range(len(y)):
                fp = f'D:/BCIIV2b_3chan_tf/B0{s}{s1}/{c}/{i:03}.png'
                fd = f'D:/BCIIV2b_describe/B0{s}{s1}_{i:03}_{c}.png'
                copyfile(fp, fd)
                with open(f'D:/BCIIV2b_describe/B0{s}{s1}_{i:03}_{c}.txt', "w", encoding='utf-8') as f:
                    f.write('A grayscale time-frequency graph of motor imagery, '
                            f'showing the time-frequency data of the {c} channel of the {s_name[s - 1]} subject '
                            f'in the BCIIV 2B dataset when imagining {type_name[y[i]]} movement. '
                            'The image size is 256×256.')
    for s1 in ('04E', '05E'):
        y = load(f'D:/BCIIV2b_3chan/B0{s}{s1}_label.npy')
        for c in chan_name:
            for i in range(len(y)):
                fp = f'D:/BCIIV2b_3chan_tf/B0{s}{s1}/{c}/{i:03}.png'
                fd = f'D:/BCIIV2b_describe/B0{s}{s1}_{i:03}_{c}.png'
                copyfile(fp, fd)
                with open(f'D:/BCIIV2b_describe/B0{s}{s1}_{i:03}_{c}.txt', "w", encoding='utf-8') as f:
                    f.write('A grayscale time-frequency graph of motor imagery, '
                            f'showing the time-frequency data of the {c} channel of the {s_name[s - 1]} subject '
                            f'in the BCIIV 2B dataset. '
                            'The image size is 256×256.')
