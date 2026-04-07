import re
from matplotlib import pyplot as plt
from celltune.features.feature_utils import get_feature_display_names


class ASTNode:
    """Abstract base class for all formula nodes."""
    def evaluate(self, item):
        raise NotImplementedError("Subclasses must implement evaluate")

    def to_text(self):
        raise NotImplementedError("Subclasses must implement to_text")


class ItemNode(ASTNode):
    def __init__(self, rule_name):
        self.rule_name = rule_name  

    def evaluate(self, mask_dict):
        # Retrieve the boolean array from the dictionary using the rule name
        if self.rule_name not in mask_dict:
            return None
        return mask_dict[self.rule_name]

    def to_text(self):
        return self.rule_name


class NotNode(ASTNode):
    def __init__(self, operand):
        self.operand = operand

    def evaluate(self, mask_dict):
        if isinstance(self.operand, ItemNode) and (self.operand.rule_name not in mask_dict):
                return None
        else:
            operand_eval = self.operand.evaluate(mask_dict)
            if operand_eval is None:
                return None
            else:
                return ~operand_eval

    def to_text(self):
        return f"!{self.operand.to_text()}"


class AndNode(ASTNode):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def evaluate(self, mask_dict):
        left_eval = self.left.evaluate(mask_dict)
        right_eval = self.right.evaluate(mask_dict)
        if left_eval is None and right_eval is None:
            return None
        elif left_eval is None:
            return right_eval
        elif right_eval is None:
            return left_eval
        else:
            return left_eval & right_eval

    def to_text(self):
        left = self.left.to_text()
        right = self.right.to_text()
        return f"({left} & {right})"

class OrNode(ASTNode):
    def __init__(self, left, right):
        self.left = left
        self.right = right

    def evaluate(self, mask_dict):
        left_eval = self.left.evaluate(mask_dict)
        right_eval = self.right.evaluate(mask_dict)
        if left_eval is None and right_eval is None:
            return None
        elif left_eval is None:
            return right_eval
        elif right_eval is None:
            return left_eval
        else:
            return left_eval | right_eval
        
    def to_text(self):
        return f"({self.left.to_text()} | {self.right.to_text()})"


def is_valid_string(s):
    # Use regex to check if the string contains only alphanumeric characters, underscores, and hyphens
    return bool(re.fullmatch(r'^[a-zA-Z0-9_-]+$', s))



class FormulaTree:
    def __init__(self, items=None):
        """
        Initialize with a list of items (combined with &) 
        """
        self.root = None
        if items:
            self.root = self._build_and_expression(items)
            self.items = items
        else:
            self.items = []

    def _build_and_expression(self, items):
        """Helper to create an initial AND expression with all items."""
        if not items:
            return None
        nodes = [ItemNode(item) for item in items]
        # Combine nodes with AndNode
        current = nodes[0]
        for node in nodes[1:]:
            current = AndNode(current, node)
        return current

    def add_item(self, new_item):
        """Add a new item to the formula, combining with current root via AND."""
        if new_item in self.items:
            return
        new_node = ItemNode(new_item)
        self.items.append(new_item)
        if not self.root:
            self.root = new_node
        else:
            self.root = AndNode(self.root, new_node)

    def remove_item(self, item_name):
        """Remove an item from the formula by rule name."""
        if not self.root:
            raise ValueError("Formula is empty.")
        if item_name not in self.items:
            return
        
        self.items.pop(self.items.index(item_name))

        if len(self.items) == 0:
            # Remove last item
            self.root = None
        else:
            # Recursively search and remove the item
            self.root = self._remove_item_recursive(self.root, item_name)

    def _remove_item_recursive(self, node, item_name):
        """Helper function to recursively remove an item node by rule name."""
        if isinstance(node, ItemNode):
            return None if node.rule_name == item_name else node

        elif isinstance(node, NotNode):
            node.operand = self._remove_item_recursive(node.operand, item_name)
            if not node.operand:
                return None
            return node

        elif isinstance(node, AndNode) or isinstance(node, OrNode):
            node.left = self._remove_item_recursive(node.left, item_name)
            node.right = self._remove_item_recursive(node.right, item_name)
            
            # Simplify if either side is None
            if not node.left:
                return node.right
            if not node.right:
                return node.left
            return node
        return node

    def update_expression(self, new_expression):
        """Replace the current formula with a new parsed expression."""
        self.root = self.parse(new_expression)

    def parse(self, expression):
        """Parse the expression into an AST"""	
        tokens = re.findall(r'[\w]+|[&|!()]', expression)
        self.root = self._parse_expression(tokens)
        if tokens:  # There should be no remaining tokens if parsing is complete
            raise ValueError("Unexpected tokens remaining after parsing.")
        return self.root	

    def _parse_expression(self, tokens):
        def parse_primary():
            try:
                token = tokens.pop(0)
            except IndexError:
                raise ValueError ('Invalid formula: Unbalanced expression')
            if is_valid_string(token):  # It's a rule name
                if token not in self.items:
                    raise ValueError(f'No gate exists for {token}! please create a gate and try again')
                return ItemNode(token)
            elif token == '!':
                return NotNode(parse_primary())
            elif token == '(':
                node = parse_or()
                tokens.pop(0)  # pop the closing ')'
                return node
            raise ValueError(f"Unexpected token: {token}")

        def parse_and():
            node = parse_primary()
            while tokens and tokens[0] == '&':
                tokens.pop(0)  # pop the '&'
                node = AndNode(node, parse_primary())
            return node

        def parse_or():
            node = parse_and()
            while tokens and tokens[0] == '|':
                tokens.pop(0)  # pop the '|'
                node = OrNode(node, parse_and())
            return node

        return parse_or()

    def evaluate(self, mask_dict):
        if not self.root:
            raise ValueError("Empty formula")
        root_eval = self.root.evaluate(mask_dict)
        if root_eval is None:
            return True
        else:
            return root_eval.astype(bool)

    def to_text(self):
        if not self.root:
            return ""
        text = self.root.to_text()
        if not isinstance(self.root, ItemNode):
            # Remove surrounding parentheses
            text = text#[1:-1]
        return text

    def to_colored_text_old_format(self, colorlist):
        text = self.to_text()
        if self.root:
            for i, item in enumerate(self.items):
                if len(self.items) == 1:
                    text = re.sub(re.escape(item), f'<span style="color: {colorlist[i % len(colorlist)]};">{item}</span>', text, count=1)
                else:
                    text = re.sub(re.escape(item + ' '), f'<span style="color: {colorlist[i % len(colorlist)]};">{item} </span>', text, count=1)
                    text = re.sub(re.escape(item + ')'), f'<span style="color: {colorlist[i % len(colorlist)]};">{item})</span>', text, count=1)

        if text == "":
            text = f"<span style='color: #808080'>None</span>"
        
        return text

    def to_colored_text(self, colorlist, use_display_names=True, low_gates=[], filter_by_populations_list=[]):
        text = self.to_text()
        if self.root:
            for i, item in enumerate(self.items):
                # Get display name and add superscript if needed
                item_display_name = get_feature_display_names(item) if use_display_names else item
                item_display_name = (item_display_name + "<sup>lo</sup>") if item in low_gates else item_display_name
                # Create the colored span with the display name
                styled_item_text = f'<span style="color: {colorlist[i % len(colorlist)]};">{item_display_name}</span>'
                
                if len(self.items) == 1:
                    text = re.sub(re.escape(item), styled_item_text, text, count=1)
                else:
                    # Handle cases with space and parenthesis
                    text = re.sub(re.escape(item + ' '), styled_item_text + ' ', text, count=1)
                    text = re.sub(re.escape(item + ')'), styled_item_text + ')', text, count=1)

        if text == "":
            text = f"<span style='color: #808080'>None</span>"

        if filter_by_populations_list:
            # Add population list with black brackets
            populations_text = []
            for i, pop in enumerate(filter_by_populations_list):
                populations_text.append(f'<span style="color: {colorlist[i % len(colorlist)]}">{pop}</span>')
            
            text += f'<br><span style="color: black;">[</span>{", ".join(populations_text)}<span style="color: black;">]</span>'

        return text

    def get_item_list(self):
        return self.items


    def plot_tree(self):
        """Plot the logical expression tree starting from self.root."""
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('off')  # Turn off axis display for a cleaner tree visualization

        # Recursive function to plot nodes
        def plot_node(node, x, y, dx, depth):
            """Plot the current node and its children."""
            if node is None:
                return

            # Draw the current node
            ax.text(x, y, node.to_text(), ha='center', va='center',
                    bbox=dict(facecolor='lightblue', edgecolor='black', boxstyle='round,pad=0.3'))

            # Plot children if present
            if isinstance(node, NotNode):
                # NotNode has only one child
                child = node.operand
                ax.plot([x, x], [y - 0.05, y - depth], 'k-')  # Draw edge
                ax.text(x, y - depth / 2, 'NOT', ha='center', va='center', color='red')
                plot_node(child, x, y - depth, dx / 2, depth)

            elif isinstance(node, AndNode) or isinstance(node, OrNode):
                # AndNode and OrNode have two children
                left, right = node.left, node.right

                # Draw edges to left and right children
                ax.plot([x, x - dx], [y - 0.05, y - depth], 'k-')  # Left edge
                ax.plot([x, x + dx], [y - 0.05, y - depth], 'k-')  # Right edge

                # Label the connection based on the node type
                operator_text = 'AND' if isinstance(node, AndNode) else 'OR'
                ax.text(x, y - depth / 2, operator_text, ha='center', va='center', color='green')

                # Recursively plot the left and right children
                plot_node(left, x - dx, y - depth, dx / 1.5, depth)
                plot_node(right, x + dx, y - depth, dx / 1.5, depth)

        # Start plotting from the root node
        plot_node(self.root, x=0.5, y=1, dx=0.2, depth=0.15)
        plt.show()
        
    def categorize_operands(self):
        """Traverse the AST and categorize operands into must_have, or_expression, and not lists."""
        markers = {
            'must_have': [],
            'or_expression': [],
            'not': []
        }

        if self.root:
            self._categorize_operands_recursive(self.root, markers, inside_or=False)
        return markers

    def _categorize_operands_recursive(self, node, markers, inside_or):
        """Helper function to recursively traverse the AST and categorize operands."""
        if isinstance(node, ItemNode):
            # Add to or_expression if inside an OR expression, otherwise to must_have
            if inside_or:
                if node.rule_name not in markers['or_expression']:
                    markers['or_expression'].append(node.rule_name)
            else:
                if node.rule_name not in markers['must_have']:
                    markers['must_have'].append(node.rule_name)
        elif isinstance(node, NotNode):
            # Add the operand to the not list
            if isinstance(node.operand, ItemNode):
                if node.operand.rule_name not in markers['not']:
                    markers['not'].append(node.operand.rule_name)
            else:
                self._categorize_operands_recursive(node.operand, markers, inside_or)
        elif isinstance(node, AndNode):
            # Traverse both left and right children, keeping the inside_or context
            self._categorize_operands_recursive(node.left, markers, inside_or)
            self._categorize_operands_recursive(node.right, markers, inside_or)
        elif isinstance(node, OrNode):
            # Traverse both left and right children, setting inside_or to True
            self._categorize_operands_recursive(node.left, markers, inside_or=True)
            self._categorize_operands_recursive(node.right, markers, inside_or=True)
