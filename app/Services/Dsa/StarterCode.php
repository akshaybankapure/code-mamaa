<?php

namespace App\Services\Dsa;

use InvalidArgumentException;

/**
 * Builds LeetCode-style starter code in every language from one signature:
 * ['params' => [['nums', 'int[]'], ['target', 'int']], 'returns' => 'int[]'].
 *
 * Types: int, long, double, bool, string, char, void, ListNode, TreeNode, and arrays of any
 * of the scalar types with [] (nested up to two levels, e.g. int[][], string[][]).
 */
class StarterCode
{
    public const LANGUAGES = ['javascript', 'python', 'cpp', 'java'];

    private const SCALARS = ['int', 'long', 'double', 'bool', 'string', 'char', 'void', 'ListNode', 'TreeNode'];

    public static function isValidType(string $type, bool $allowVoid = false): bool
    {
        $base = preg_replace('/(\[\])+$/', '', $type);
        $depth = (strlen($type) - strlen($base)) / 2;

        if (! in_array($base, self::SCALARS, true) || $depth > 2) {
            return false;
        }
        if ($base === 'void') {
            return $allowVoid && $depth === 0;
        }

        return ! (in_array($base, ['ListNode', 'TreeNode'], true) && $depth > 1);
    }

    /** @return array<string, string> */
    public static function generate(string $name, array $signature): array
    {
        $params = $signature['params'] ?? [];
        $returns = $signature['returns'] ?? 'void';
        foreach ($params as [$p, $t]) {
            if (! preg_match('/^[A-Za-z_]\w*$/', $p) || ! self::isValidType($t)) {
                throw new InvalidArgumentException("Bad parameter: {$p} {$t}");
            }
        }
        if (! self::isValidType($returns, true) || ! preg_match('/^[A-Za-z_]\w*$/', $name)) {
            throw new InvalidArgumentException('Bad function name or return type.');
        }

        return [
            'javascript' => self::javascript($name, $params, $returns),
            'python' => self::python($name, $params, $returns),
            'cpp' => self::cpp($name, $params, $returns),
            'java' => self::java($name, $params, $returns),
        ];
    }

    private static function split(string $type): array
    {
        $base = preg_replace('/(\[\])+$/', '', $type);

        return [$base, (strlen($type) - strlen($base)) / 2];
    }

    private static function javascript(string $name, array $params, string $returns): string
    {
        $map = ['int' => 'number', 'long' => 'number', 'double' => 'number', 'bool' => 'boolean', 'string' => 'string',
            'char' => 'character', 'void' => 'void', 'ListNode' => 'ListNode', 'TreeNode' => 'TreeNode'];
        $t = function ($type) use ($map) {
            [$base, $depth] = self::split($type);

            return $map[$base].str_repeat('[]', $depth);
        };
        $doc = ['/**'];
        foreach ($params as [$p, $type]) {
            $doc[] = " * @param {{$t($type)}} {$p}";
        }
        $doc[] = " * @return {{$t($returns)}}";
        $doc[] = ' */';
        $args = implode(', ', array_column($params, 0));

        return implode("\n", $doc)."\nfunction {$name}({$args}) {\n    \n}\n";
    }

    private static function python(string $name, array $params, string $returns): string
    {
        $map = ['int' => 'int', 'long' => 'int', 'double' => 'float', 'bool' => 'bool', 'string' => 'str',
            'char' => 'str', 'void' => 'None', 'ListNode' => 'Optional[ListNode]', 'TreeNode' => 'Optional[TreeNode]'];
        $t = function ($type) use ($map) {
            [$base, $depth] = self::split($type);
            $out = $map[$base];
            for ($i = 0; $i < $depth; $i++) {
                $out = "List[{$out}]";
            }

            return $out;
        };
        $args = implode(', ', array_merge(['self'], array_map(fn ($p) => "{$p[0]}: {$t($p[1])}", $params)));

        return "class Solution:\n    def {$name}({$args}) -> {$t($returns)}:\n        pass\n";
    }

    private static function cpp(string $name, array $params, string $returns): string
    {
        $map = ['int' => 'int', 'long' => 'long long', 'double' => 'double', 'bool' => 'bool', 'string' => 'string',
            'char' => 'char', 'void' => 'void', 'ListNode' => 'ListNode*', 'TreeNode' => 'TreeNode*'];
        $t = function ($type, bool $param = false) use ($map) {
            [$base, $depth] = self::split($type);
            $out = $map[$base];
            for ($i = 0; $i < $depth; $i++) {
                $out = "vector<{$out}>";
            }

            return $param && ($depth > 0 || $base === 'string') ? "{$out}&" : $out;
        };
        $args = implode(', ', array_map(fn ($p) => "{$t($p[1], true)} {$p[0]}", $params));

        return "class Solution {\npublic:\n    {$t($returns)} {$name}({$args}) {\n        \n    }\n};\n";
    }

    private static function java(string $name, array $params, string $returns): string
    {
        $map = ['int' => 'int', 'long' => 'long', 'double' => 'double', 'bool' => 'boolean', 'string' => 'String',
            'char' => 'char', 'void' => 'void', 'ListNode' => 'ListNode', 'TreeNode' => 'TreeNode'];
        $boxed = ['int' => 'Integer', 'long' => 'Long', 'double' => 'Double', 'bool' => 'Boolean', 'string' => 'String',
            'char' => 'Character', 'ListNode' => 'ListNode', 'TreeNode' => 'TreeNode'];
        $t = function ($type, bool $isReturn = false) use ($map, $boxed) {
            [$base, $depth] = self::split($type);
            // Return lists of lists as List<List<T>>, the way interview problems usually phrase it.
            if ($isReturn && $depth === 2 && $base !== 'char') {
                return "List<List<{$boxed[$base]}>>";
            }

            return $map[$base].str_repeat('[]', $depth);
        };
        $args = implode(', ', array_map(fn ($p) => "{$t($p[1])} {$p[0]}", $params));

        return "class Solution {\n    public {$t($returns, true)} {$name}({$args}) {\n        \n    }\n}\n";
    }
}
