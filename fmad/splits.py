"""Speaker-disjoint split, gender balanced. Actor sex comes from CREMA-D's VideoDemographics.csv."""
MALE = set(map(int, """1001 1005 1011 1014 1015 1016 1017 1019 1022 1023 1026 1027 1031 1032 1033 1034 1035 1036 1038 1039 1040 1041 1042 1044 1045 1048 1050 1051 1057 1059 1062 1064 1065 1066 1067 1068 1069 1070 1071 1077 1080 1081 1083 1085 1086 1087 1088 1090""".split()))
_ALL = list(range(1001, 1092))
_F = [s for s in _ALL if s not in MALE]
_M = [s for s in _ALL if s in MALE]
TEST = set(_F[::5][:8] + _M[::6][:8])
VAL = set([s for s in _F if s not in TEST][::14][:3] + [s for s in _M if s not in TEST][::16][:3])


def split_of(actor):
    return "test" if actor in TEST else "val" if actor in VAL else "train"


def speakers(part):
    return [s for s in _ALL if split_of(s) == part]


def gender(actor):
    return int(actor in MALE)
